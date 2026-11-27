// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "depth.h"

#include <loomcxx/command.h>
#include <loomcxx/numeric.h>
#include <stdfloat>

namespace depth = inkling::depth;
namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using BFloat16 = std::bfloat16_t;
template <typename T> using Buffer = loom::type::buffer<T>;
using Bytes = Buffer<const unsigned char>;

namespace {
enum Slot : unsigned { embedding, prelude, midpoint, coda, second_midpoint, first_end, second_end };

[[loom::inline]] constexpr depth::Sources with_current(unsigned boundaries, unsigned count) {
  unsigned shift = 3 * count;
  return {(boundaries & ((1u << shift) - 1u)) | (depth::current_slot << shift), count + 1};
}
}  // namespace

[[loom::inline]] depth::Visit inkling_visit_depth(unsigned visit, unsigned layer) {
  unsigned block = layer / 6;
  bool boundary = layer % 6 == 0;
  bool second_pass = visit >= 18 && visit < 30;
  // The second pass reads the first midpoint while writing its own. The
  // third pass can reuse the first midpoint's slot after that pass retires.
  unsigned middle = second_pass ? second_midpoint : midpoint;
  unsigned boundaries = embedding | (prelude << 3) | (middle << 6) | (coda << 9);
  unsigned saved = boundary ? (boundaries >> (3 * block)) & (depth::slots - 1) : depth::current_slot;
  unsigned previous = 0;
  if (second_pass) previous = midpoint | (first_end << 3);
  if (visit >= 30 && visit < 42) previous = second_midpoint | (second_end << 3);
  return {saved, with_current(boundaries, block + !boundary), with_current(boundaries, block + 1), previous};
}

// A visit always replaces its current state. A block boundary also retains
// the same normalized row for later visits and recurrent passes.
template <typename Input>
LOOM_INLINE static void snapshot(const unsigned* epoch, const Input* hidden, unsigned slot, float* bank) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    float values[depth::columns_per_thread];
    float squares = 0.f;
    [[loom::unroll]] for (unsigned k = 0; k < depth::columns_per_thread; ++k) {
      float value = float(hidden[row * depth::channels + k * depth::threads + lane]);
      values[k] = value;
      squares += value * value;
    }
    float scale = depth::inverse_rms(squares);
    [[loom::unroll]] for (unsigned k = 0; k < depth::columns_per_thread; ++k) {
      unsigned channel = k * depth::threads + lane;
      float value = values[k] * scale;
      bank[(row * depth::slots + depth::current_slot) * depth::channels + channel] = value;
      if (slot < depth::current_slot) bank[(row * depth::slots + slot) * depth::channels + channel] = value;
    }
  }
}

[[loom::kernel(depth::row_grid<4>)]] void inkling_depth_snapshot(const unsigned* epoch, const BFloat16* hidden, unsigned slot, float* bank) {
  snapshot(epoch, hidden, slot, bank);
}

// Attention publishes its FP32 residual into the transient slot. Saved
// block and pass endpoints remain available for the feed-forward query.
[[loom::kernel(depth::row_grid<8>)]] void inkling_depth_post_norm(const unsigned* epoch, const float* residual, float* bank) {
  snapshot(epoch, residual, depth::current_slot, bank);
}

template <typename Gain>
[[loom::kernel(depth::row_grid<8>)]] static void inkling_norm_input_rows(const unsigned* epoch, const BFloat16* input, const Gain* gain, BFloat16* output) {
  depth::normalize_weighted<depth::Mean::reciprocal_product>(epoch, input, gain, output);
}

LOOM_COMMAND_PROGRAM void inkling_norm_input(unsigned rows, unsigned units, bool bf16_gain, [[loom::launch]] Buffer<const unsigned> epoch, Buffer<const BFloat16> input, Bytes gain, Buffer<BFloat16> output) {
  using loom::buffer::cast;
  if (bf16_gain) kernel::launch<inkling_norm_input_rows<BFloat16>>(kernel::workload(rows, units), epoch, input, cast<const BFloat16>(gain), output);
  else kernel::launch<inkling_norm_input_rows<float>>(kernel::workload(rows, units), epoch, input, cast<const float>(gain), output);
}

// One workgroup owns a token. The visit packs its contributing slots in
// three-bit fields, oldest first. Keep each loaded row in registers while
// reducing its dot product so the weighted sum needs no second bank read.
template <bool ApplyWeight, typename Gain, typename Output>
LOOM_INLINE static void mix_depth(const unsigned* epoch, const float* bank, unsigned order, unsigned count, const float* queries, unsigned query_row, const Gain* weight, Output* output) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    float sums[depth::columns_per_thread]{};
    float peak = -loom::infinity();
    float mass = 0.f;
    for (unsigned i = 0; i < count; ++i) {
      unsigned slot = (order >> (3 * i)) & (depth::slots - 1);
      float values[depth::columns_per_thread];
      float dot = 0.f;
      [[loom::unroll]] for (unsigned k = 0; k < depth::columns_per_thread; ++k) {
        unsigned channel = k * depth::threads + lane;
        float value = bank[(row * depth::slots + slot) * depth::channels + channel];
        values[k] = value;
        dot += value * queries[query_row * depth::channels + channel];
      }
      // Attention over depth uses the square root of the hidden width (48).
      float score = kernel::workgroup::reduce::addf(dot) / 48.f;
      float next_peak = loom::scalar::maxnumf(peak, score);
      float retained = approximate::expf(peak - next_peak);
      float added = approximate::expf(score - next_peak);
      mass = mass * retained + added;
      peak = next_peak;
      [[loom::unroll]] for (unsigned k = 0; k < depth::columns_per_thread; ++k) sums[k] = sums[k] * retained + values[k] * added;
    }
    float squares = 0.f;
    [[loom::unroll]] for (unsigned k = 0; k < depth::columns_per_thread; ++k) {
      sums[k] /= mass;
      squares += sums[k] * sums[k];
    }
    float scale = depth::inverse_rms(squares);
    [[loom::unroll]] for (unsigned k = 0; k < depth::columns_per_thread; ++k) {
      unsigned channel = k * depth::threads + lane;
      if constexpr (ApplyWeight) output[row * depth::channels + channel] = BFloat16(sums[k] * scale * float(weight[channel]));
      else output[row * depth::mixture_stride + channel] = sums[k];
    }
    if constexpr (!ApplyWeight) {
      if (lane == 0) output[row * depth::mixture_stride + depth::channels] = scale;
    }
  }
}

// Ordinary visits publish BF16 inputs directly to their projection.
template <typename Gain>
[[loom::kernel(depth::row_grid<4>)]] static void inkling_mix_weighted(const unsigned* epoch, const float* bank, unsigned order, unsigned count, const float* queries, unsigned query_row, const Gain* gain, BFloat16* output) {
  mix_depth<true>(epoch, bank, order, count, queries, query_row, gain, output);
}

LOOM_COMMAND_PROGRAM void inkling_depth_input(unsigned rows, unsigned units, bool bf16_gain, unsigned order, unsigned count, unsigned query_row, [[loom::launch]] Buffer<const unsigned> epoch, Buffer<const float> bank, Buffer<const float> queries, Bytes gain, Buffer<BFloat16> output) {
  using loom::buffer::cast;
  if (bf16_gain) kernel::launch<inkling_mix_weighted<BFloat16>>(kernel::workload(rows, units), epoch, bank, order, count, queries, query_row, cast<const BFloat16>(gain), output);
  else kernel::launch<inkling_mix_weighted<float>>(kernel::workload(rows, units), epoch, bank, order, count, queries, query_row, cast<const float>(gain), output);
}

// Recurrent visits pass two FP32 mixtures and their scales to the controller.
[[loom::kernel(depth::row_grid<4>)]] void inkling_depth_raw(const unsigned* epoch, const float* bank, unsigned order, unsigned count, const float* queries, unsigned query_row, float* output) {
  mix_depth<false, float>(epoch, bank, order, count, queries, query_row, nullptr, output);
}
