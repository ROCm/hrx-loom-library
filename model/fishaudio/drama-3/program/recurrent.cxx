// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include "cohort.h"
#include <stdfloat>
#include <loomcxx/scalar.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>

namespace k = loom::kernel;
namespace m = loom::scalar;
namespace a = loom::scalar::approximate;

using Fragment = float __attribute__((ext_vector_type(32)));
using Matrix = loom::type::buffer<float>;
using Offset = loom::type::offset;
struct StateUpdate {
  // The caller's 32 consecutive keys of one value column.
  Fragment state;
  // Query dot product summed across all four fragments of the column.
  float output;
};

LOOM_TEMPLATE_DECL("gated_delta.update_128")
StateUpdate update_column(Fragment prior, Fragment query, Fragment key, float value, float decay, float beta);

struct FactoredUpdate {
  // Updated column fragment used for the current query.
  Fragment state;
  // Query result across all four lanes of the column.
  float output;
  // Gated residual shared by every fragment of the column.
  float delta;
};
LOOM_TEMPLATE_DECL("gated_delta.update_128.factored")
FactoredUpdate factor_column(Fragment prior, Fragment query, Fragment key, float value, float decay, float beta);
LOOM_TEMPLATE_DECL("gated_delta.replay_128")
Fragment replay_column(Fragment prior, Fragment key, float decay, float delta);

namespace {
constexpr unsigned threads = 64;
constexpr unsigned width = 128;
constexpr unsigned value_heads = 32;
constexpr unsigned value_width = value_heads * width;
constexpr unsigned channels = 8192;
constexpr unsigned cluster_size = 4;
constexpr unsigned fragment_keys = width / cluster_size;

// One single-voice command owns one pending update per recurrent layer.
// Each pair of value heads shares a key head.
struct LayerFactors {
  // Normalized key fragments, in key-head order.
  float keys[value_width / 2];
  // Per-head decay, or -1 when this frame started a fresh stream.
  float decays[value_heads];
  // One gated correction per output column.
  float deltas[value_width];
};

enum class Publication { immediate, defer, replay };

static inline fish::Configuration scan_grid(unsigned streams) {
  return {{value_width / (threads / cluster_size), streams, 1}, {threads, 1, 1}};
}
static inline fish::Configuration step_grid(unsigned rows) {
  return {{value_heads, rows, 1}, {width, 1, 1}};
}

// State is indexed by resident slot and layer. Queries, gates, and output
// use the compact row index, which can change every time a voice is offered.
[[loom::inline]] auto state_fragment(Matrix matrix, Offset slot_at, unsigned layer, unsigned column, unsigned key) {
  unsigned element = (layer * value_width + column) * width + key;
  return loom::buffer::view<fragment_keys>(matrix, slot_at + Offset{element * sizeof(float)}, {});
}

template<class Storage>
[[loom::inline]] static Fragment restore_column(Storage storage, Fragment key, float decay, float delta) {
  Fragment base = decay >= 0.0f ? loom::vector::load<Fragment>(storage, {0}) : Fragment{};
  return replay_column(base, key, decay >= 0.0f ? decay : 0.0f, delta);
}

struct HeadInput {
  // This cluster lane's normalized query fragment.
  Fragment query;
  // Corresponding normalized key fragment.
  Fragment key;
  // Beginning of the packed value row, after all query and key heads.
  const float* values;
  // Multiplier for the carried matrix.
  float decay;
  // Gate on the residual for this head.
  float beta;

  [[loom::inline]] StateUpdate advance(Fragment prior, unsigned column) const {
    return update_column(prior, query, key, values[column], decay, beta);
  }
};

[[loom::inline]] HeadInput head_input(const float* qkv, const float* gates, unsigned row, unsigned head, unsigned key) {
  const float* input = qkv + row * channels;
  unsigned at = head / 2 * width + key;
  auto q = loom::buffer::view<fragment_keys>(input + at, {});
  auto k = loom::buffer::view<fragment_keys>(input + value_width / 2 + at, {});
  unsigned gate = 2 * (row * value_heads + head);
  return {loom::vector::load<Fragment>(q, {0}), loom::vector::load<Fragment>(k, {0}),
          input + value_width, gates[gate], gates[gate + 1]};
}

[[loom::inline, loom::fastmath]] float inverse_rms(float square) {
  return a::rsqrtf(k::workgroup::reduce::addf(square) / float(width) + 1.0e-6f);
}
[[loom::inline, loom::fastmath]] float gated_output(float x, float inverse, std::bfloat16_t gain, float z) {
  return (x * inverse * float(gain)) * a::siluf(z);
}
}  // namespace

[[loom::inline]] Offset fish_gdn_pending_bytes() {
  return Offset{fish::state::recurrent_layers * sizeof(LayerFactors)};
}
#define FISH_KERNEL(grid) extern "C" [[loom::kernel(fish::grid), loom::fastmath]]

// Compact rows belonging to a request are contiguous. Each row carries slot,
// absolute position, time within this offered span, and span length. The input
// tail stays indexed by resident slot across repacking. slot_stride counts F32
// elements between the starts of two independently backed slots.
// A prediction cohort has one row per slot. Its lane owns the history for
// its channels and can replace the oldest tap after reading it. A prompt can
// contain several rows for one slot, so its tail is published separately.
template<bool Publish, class History>
[[loom::inline, loom::fastmath]] static void filter_channels(const unsigned* rows, const float* qkv, const _Float16* taps,
    History* history, float* result, unsigned layer, unsigned slot_stride) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  unsigned slot = rows[row * 4];
  unsigned pos = rows[row * 4 + 1];
  unsigned within = Publish ? 0u : rows[row * 4 + 2];
  for (unsigned head = k::workgroup::id.x; head < channels / width; head += k::workgroup::count.x) {
    float values[2];
    float square = 0.0f;
    [[loom::unroll]] for (unsigned i = 0; i < 2; ++i) {
      unsigned c = head * width + lane + i * threads;
      float sum = 0.0f;
      [[loom::unroll]] for (unsigned delay = 0; delay < 4; ++delay) {
        if (delay <= pos) {
          float x = delay <= within ? qkv[(row - delay) * channels + c]
               : history[static_cast<unsigned long long>(slot) * slot_stride + (layer * 3 + (pos - delay) % 3) * channels + c];
          sum += x * float(taps[4 * c + 3 - delay]);
        }
      }
      if constexpr (Publish) {
        auto at = static_cast<unsigned long long>(slot) * slot_stride + (layer * 3 + pos % 3) * channels + c;
        history[at] = qkv[row * channels + c];
      }
      values[i] = a::siluf(sum);
      square += values[i] * values[i];
    }
    float scale = 1.0f;
    if (head < 32) {
      float norm = k::workgroup::reduce::addf(square);
      scale = a::rsqrtf(m::maximumf(norm, 1.0e-12f));
      if (head < 16) scale *= 0.08838834764831845f;
    }
    [[loom::unroll]] for (unsigned i = 0; i < 2; ++i)
      result[row * channels + head * width + lane + i * threads] = values[i] * scale;
  }
}

FISH_KERNEL(row_panels) void fish_gdn_convolve(const unsigned* rows, const float* qkv, const _Float16* taps,
    const float* history, float* result, unsigned layer, unsigned slot_stride) {
  filter_channels<false>(rows, qkv, taps, history, result, layer, slot_stride);
}

// Only the last three rows of each span survive in the causal filter.
FISH_KERNEL(rows_xy) void fish_gdn_publish_tail(const unsigned* spans, const float* qkv, float* history, unsigned layer, unsigned slot_stride) {
  unsigned channel = k::workgroup::id.x * threads + k::workitem::id.x;
  const unsigned* span = spans + k::workgroup::id.y * 4;
  unsigned slot = span[0], absolute = span[1], begin = span[2], count = span[3];
  for (unsigned i = count > 3 ? count - 3 : 0; i < count; ++i) {
    auto target = static_cast<unsigned long long>(slot) * slot_stride + (layer * 3 + (absolute + i) % 3) * channels;
    history[target + channel] = qkv[(begin + i) * channels + channel];
  }
}

[[loom::inline, loom::fastmath]] static void compute_row_gates(const float* alpha, const float* beta, const std::bfloat16_t* a_log,
    const std::bfloat16_t* bias, float* gates) {
  unsigned head = k::workitem::id.x;
  unsigned row = k::workgroup::id.y;
  if (head < value_heads) {
    unsigned at = row * value_heads + head;
    gates[2 * at] = a::expf(-a::softplusf(alpha[at] + float(bias[head])) * a::expf(float(a_log[head])));
    gates[2 * at + 1] = a::logisticf(beta[at]);
  }
}

FISH_KERNEL(rows_xy) void fish_gdn_gates(const float* alpha, const float* beta, const std::bfloat16_t* a_log,
    const std::bfloat16_t* bias, float* gates) {
  compute_row_gates(alpha, beta, a_log, bias, gates);
}

FISH_KERNEL(row_panels) void fish_gdn_filter_step(const unsigned* rows, const float* qkv, const _Float16* taps,
    float* history, float* result, unsigned layer, unsigned slot_stride,
    const float* alpha, const float* beta, const std::bfloat16_t* a_log, const std::bfloat16_t* bias, float* gates) {
  // One workgroup covers all 32 gates for the row.
  if (k::workgroup::id.x == 0) compute_row_gates(alpha, beta, a_log, bias, gates);
  filter_channels<true>(rows, qkv, taps, history, result, layer, slot_stride);
}

// Prompt rows for one slot stay in order. Each four-lane cluster keeps its
// column in registers throughout the span and publishes the matrix once.
extern "C" [[loom::kernel(scan_grid)]] void fish_gdn_scan(const unsigned* spans, const float* qkv, const float* gates,
    Matrix matrix, float* output, unsigned layer, Offset slot_stride) {
  const unsigned* span = spans + k::workgroup::id.y * 4;
  unsigned lane = k::workitem::id.x;
  unsigned column = k::workgroup::id.x * (threads / cluster_size) + lane / cluster_size;
  unsigned key = (lane % cluster_size) * fragment_keys;
  auto storage = state_fragment(matrix, loom::index::scale(loom::type::index{span[0]}, slot_stride), layer, column, key);
  Fragment state = span[1] ? loom::vector::load<Fragment>(storage, {0}) : Fragment{};
  unsigned begin = span[2], end = begin + span[3];
  for (unsigned row = begin; row < end; ++row) {
    auto input = head_input(qkv, gates, row, column / width, key);
    StateUpdate next = input.advance(state, column);
    state = next.state;
    if (lane % cluster_size == 0) output[row * value_width + column] = next.output;
  }
  loom::vector::store(state, storage, {0});
}

// A prediction contributes one row per live slot. Keeping its whole head
// in one workgroup lets the gate consume the column outputs in shared memory.
template<Publication publication>
[[loom::inline, loom::fastmath]] static void step_head(const unsigned* rows, const float* qkv, const float* gates,
    Matrix matrix, float* output, const float* z, const std::bfloat16_t* gamma, unsigned layer, Offset slot_stride,
    LayerFactors* pending, const unsigned* following, float* answers) {
  unsigned row = k::workgroup::id.y, head = k::workgroup::id.x, lane = k::workitem::id.x;
  unsigned key = (lane % cluster_size) * fragment_keys;
  Offset slot_at = loom::index::scale(loom::type::index{rows[4 * row]}, slot_stride);
  bool continuing = rows[4 * row + 1] != 0;
  Fragment previous_key{};
  float previous_decay = 0.0f;
  if constexpr (publication == Publication::replay) {
    auto keys = loom::buffer::view<fragment_keys>(pending[layer].keys + head / 2 * width + key, {});
    previous_key = loom::vector::load<Fragment>(keys, {0});
    previous_decay = pending[layer].decays[head];
    // EOS or a frame limit can retire the voice after the deferred step.
    // It still commits its matrix, without touching the unused successor input.
    if (!following[0]) {
      for (unsigned strip = 0; strip < cluster_size; ++strip) {
        unsigned column = head * width + strip * (width / cluster_size) + lane / cluster_size;
        auto storage = state_fragment(matrix, slot_at, layer, column, key);
        Fragment final = restore_column(storage, previous_key, previous_decay, pending[layer].deltas[column]);
        loom::vector::store(final, storage, {0});
      }
      return;
    }
  }
  auto input = head_input(qkv, gates, row, head, key);
  if constexpr (publication == Publication::defer) {
    if ((head & 1u) == 0 && lane < cluster_size) {
      auto keys = loom::buffer::view<fragment_keys>(pending[layer].keys + head / 2 * width + key, {});
      loom::vector::store(input.key, keys, {0});
    }
    if (lane == 0) pending[layer].decays[head] = continuing ? input.decay : -1.0f;
  }
  // All lanes reach the clustered reductions together on every strip.
  constexpr unsigned columns_per_strip = width / cluster_size;
  for (unsigned strip = 0; strip < cluster_size; ++strip) {
    unsigned c = strip * columns_per_strip + lane / cluster_size;
    unsigned column = head * width + c;
    auto storage = state_fragment(matrix, slot_at, layer, column, key);
    Fragment state{};
    if constexpr (publication == Publication::replay) {
      state = restore_column(storage, previous_key, previous_decay, pending[layer].deltas[column]);
    } else if (continuing) {
      state = loom::vector::load<Fragment>(storage, {0});
    }
    if constexpr (publication == Publication::defer) {
      auto next = factor_column(state, input.query, input.key, input.values[column], input.decay, input.beta);
      if (lane % cluster_size == 0) {
        pending[layer].deltas[column] = next.delta;
        answers[c] = next.output;
      }
    } else {
      auto next = input.advance(state, column);
      loom::vector::store(next.state, storage, {0});
      if (lane % cluster_size == 0) answers[c] = next.output;
    }
  }
  k::workgroup::barrier();
  float square = 0.0f;
  if (lane < width / 2) {
    float x = answers[lane], y = answers[lane + width / 2];
    square = x * x + y * y;
  }
  float inverse = inverse_rms(square);
  unsigned at = (row * value_heads + head) * width + lane;
  output[at] = gated_output(answers[lane], inverse, gamma[lane], z[at]);
}

extern "C" [[loom::kernel(step_grid), loom::fastmath]] void fish_gdn_step(const unsigned* rows, const float* qkv, const float* gates,
    Matrix matrix, float* output, const float* z, const std::bfloat16_t* gain, unsigned layer, Offset slot_stride) {
  LOOM_WORKGROUP float answers[width];
  step_head<Publication::immediate>(rows, qkv, gates, matrix, output, z, gain, layer, slot_stride, nullptr, nullptr, answers);
}

extern "C" [[loom::kernel(step_grid), loom::fastmath]] void fish_gdn_defer(const unsigned* rows, const float* qkv, const float* gates,
    Matrix matrix, float* output, const float* z, const std::bfloat16_t* gain, unsigned layer, Offset slot_stride, LayerFactors* pending) {
  LOOM_WORKGROUP float answers[width];
  step_head<Publication::defer>(rows, qkv, gates, matrix, output, z, gain, layer, slot_stride, pending, nullptr, answers);
}

extern "C" [[loom::kernel(step_grid), loom::fastmath]] void fish_gdn_replay(const unsigned* rows, const float* qkv, const float* gates,
    Matrix matrix, float* output, const float* z, const std::bfloat16_t* gain, unsigned layer, Offset slot_stride, LayerFactors* pending, const unsigned* following) {
  LOOM_WORKGROUP float answers[width];
  step_head<Publication::replay>(rows, qkv, gates, matrix, output, z, gain, layer, slot_stride, pending, following, answers);
}

FISH_KERNEL(row_panels) void fish_gdn_output(const float* answer, const float* z, const std::bfloat16_t* gamma, float* output) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  for (unsigned head = k::workgroup::id.x; head < value_heads; head += k::workgroup::count.x) {
    unsigned base = row * value_width + head * width;
    float x = answer[base + lane], y = answer[base + lane + threads];
    float inverse = inverse_rms(x * x + y * y);
    output[base + lane] = gated_output(x, inverse, gamma[lane], z[base + lane]);
    output[base + lane + threads] = gated_output(y, inverse, gamma[lane + threads], z[base + lane + threads]);
  }
}
#undef FISH_KERNEL
