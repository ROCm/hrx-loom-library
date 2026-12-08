// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include "batch_layout.h"
#include <loomcxx/view.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <stdfloat>
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace m = loom::scalar;

namespace {
constexpr unsigned normalization_lanes = 64;
constexpr unsigned dim = 256;
constexpr unsigned queries = 16;
constexpr unsigned groups = 2;
constexpr unsigned query_width = queries * dim;
constexpr unsigned kv_width = groups * dim;

static inline fish::Configuration attention_grid(unsigned rows, unsigned heads, unsigned rows_per_entry) {
  return {{heads, rows * rows_per_entry, 1}, {dim, 1, 1}};
}

// Both networks rotate the first 64 components. Qwen pairs its two halves.
// The acoustic transformer pairs neighbors. The remaining 192 lanes pass through.
[[loom::inline]] float rotated(const float* input, const std::bfloat16_t* scale, unsigned channel,
                               float inverse, unsigned position, bool interleaved) {
  float value = input[channel] * inverse * (1.0f + float(scale[channel]));
  if (channel >= 64) return value;
  unsigned pair = interleaved ? channel / 2 : channel % 32;
  bool second = interleaved ? (channel & 1) != 0 : channel >= 32;
  unsigned peer = interleaved ? channel ^ 1 : channel ^ 32;
  float neighbor = input[peer] * inverse * (1.0f + float(scale[peer]));
  float angle = float(position) * m::approximate::expf(float(pair) * -0.5036904890924475f);
  return value * m::approximate::cosf(angle) + (second ? neighbor : -neighbor) * m::approximate::sinf(angle);
}
}

// The Qwen projection interleaves Q and gate per head. The acoustic tower groups
// all queries before all gates. Publish Q and K after normalization and rotary,
// V as supplied, and preserve the gate for the attention output. Each attention
// layer owns a slice of the shared KV store. The first two row fields are slot
// and absolute position. Every resident slot supplies its own base and plane pitch.
extern "C" [[loom::kernel(attention_grid), loom::fastmath]] void fish_attention_prepare(const float* q_projection, const float* k_projection,
    const float* v_projection, const std::bfloat16_t* q_scale, const std::bfloat16_t* k_scale,
    const unsigned* rows, float* queries_and_gate, loom::type::buffer<_Float16> cache,
    const fish::batch::Cache* spans, unsigned layer, unsigned acoustic) {
  unsigned head = k::workgroup::id.x;
  unsigned row = k::workgroup::id.y;
  unsigned channel = k::workitem::id.x;
  unsigned slot = rows[4 * row];
  unsigned position = rows[4 * row + 1];
  bool is_query = head < queries;
  unsigned h = is_query ? head : head - queries;
  unsigned base = row * (acoustic ? 2 * query_width + 2 * kv_width : 2 * query_width);
  unsigned q_at = base + h * (acoustic ? dim : 2 * dim);
  unsigned key_at = acoustic ? base + 2 * query_width + h * dim : row * kv_width + h * dim;
  const float* input = is_query ? q_projection + q_at : k_projection + key_at;
  const std::bfloat16_t* scale = is_query ? q_scale : k_scale;
  float square = 0.0f;
  // Use a fixed four-square reduction per lane, then publish one channel per worker.
  if (channel < normalization_lanes) {
    for (unsigned d = channel; d < dim; d += normalization_lanes) square += input[d] * input[d];
  }
  float inverse = m::approximate::rsqrtf(k::workgroup::reduce::addf(square) / float(dim) + 1.0e-6f);
  float value = rotated(input, scale, channel, inverse, position, acoustic != 0);
  if (is_query) {
    unsigned target = row * (2 * query_width) + h * dim + channel;
    queries_and_gate[target] = value;
    queries_and_gate[target + query_width] = q_projection[q_at + (acoustic ? query_width : dim) + channel];
  } else {
    using Index = loom::type::index;
    using Offset = loom::type::offset;
    auto origin = spans[slot].offset;
    loom::assume(loom::predicate::range(origin, 0ULL, 0x7fffffffffffffffULL));
    unsigned cell = layer * static_cast<unsigned>(spans[slot].positions) + position;
    Offset at = Offset{origin} + loom::index::scale(Index{cell}, Offset{fish::state::kv_row_bytes});
    auto cells = loom::buffer::view<2 * kv_width>(cache, at, {});
    unsigned target = h * dim + channel;
    loom::assume(loom::predicate::range(target, 0u, kv_width - 1));
    cells[target] = _Float16(value);
    unsigned v_at = acoustic ? key_at + kv_width : key_at;
    cells[target + kv_width] = _Float16(v_projection[v_at + channel]);
  }
}
