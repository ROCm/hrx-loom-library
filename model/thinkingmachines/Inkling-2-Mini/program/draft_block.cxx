// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "draft_block.h"

#include <loomcxx/math.h>

using namespace inkling::draft;
namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;

constexpr unsigned hidden_threads = 256;
constexpr unsigned feed_threads = 128;

[[loom::kernel(row_grid<1, hidden_threads>)]] void inkling_draft_seed(const unsigned* epoch, const BFloat* anchors, const float* mask, BFloat* hidden) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    for (unsigned column = lane; column < hidden_width; column += hidden_threads) {
      hidden[Size(row) * hidden_width + column] = row % block_rows == 0
          ? anchors[Size(row / block_rows) * hidden_width + column] : BFloat(mask[column]);
    }
  }
}

// Round the residual addition before computing the shared FP32 RMS. Interior
// blocks retain the unnormalized residual. The last block only publishes the
// normalized features used by the vocabulary and recurrent projections.
template <bool keep_residual>
LOOM_INLINE static void normalize_row(bool add, const BFloat* base, const BFloat* update, const float* gamma, BFloat* residual, BFloat* output) {
  unsigned lane = kernel::workitem::id.x;
  float values[hidden_width / hidden_threads];
  float squares = 0.f;
  [[loom::unroll]] for (unsigned i = 0; i < hidden_width / hidden_threads; ++i) {
    unsigned column = i * hidden_threads + lane;
    float value = float(base[column]);
    if (add) value = float(BFloat(value + float(update[column])));
    values[i] = value;
    squares += value * value;
    if constexpr (keep_residual) residual[column] = BFloat(value);
  }
  float gain = approximate::rsqrtf(kernel::workgroup::reduce::addf(squares) / float(hidden_width) + 1.e-6f);
  [[loom::unroll]] for (unsigned i = 0; i < hidden_width / hidden_threads; ++i) {
    unsigned column = i * hidden_threads + lane;
    output[column] = BFloat(values[i] * gain * gamma[column]);
  }
}

[[loom::kernel(row_grid<1, hidden_threads>)]] void inkling_draft_add_norm(const unsigned* epoch, bool add, const BFloat* base, const BFloat* update, const float* gamma, BFloat* hidden, BFloat* normalized) {
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    Size offset = Size(row) * hidden_width;
    normalize_row<true>(add, base + offset, update + offset, gamma, hidden + offset, normalized + offset);
  }
}

// The first row of each eight-position block is the anchor. Only live mask
// positions have output features, packed at the prefix supplied by the epoch.
[[loom::kernel(row_grid<1, hidden_threads>)]] void inkling_draft_pack_features(const unsigned* requests, const unsigned* depths, const BFloat* base, const BFloat* update, const float* gamma, BFloat* packed) {
  constexpr unsigned guesses = block_rows - 1;
  unsigned owners = requests[0];
  for (unsigned row = kernel::workgroup::id.x; row < owners * guesses; row += unsigned(kernel::workgroup::count.x)) {
    unsigned owner = row / guesses, step = row % guesses;
    if (step >= depths[owner]) continue;
    Size input = (Size(owner) * block_rows + step + 1) * hidden_width;
    Size output = (Size(depths[owners + owner]) + step) * hidden_width;
    normalize_row<false>(true, base + input, update + input, gamma, nullptr, packed + output);
  }
}

[[loom::kernel(row_grid<8, feed_threads>)]] void inkling_draft_swiglu(const unsigned* epoch, const BFloat* gate_up, BFloat* output) {
  constexpr unsigned packets_per_row = feed_width / feed_threads;
  unsigned lane = kernel::workitem::id.x;
  for (unsigned packet = kernel::workgroup::id.x; packet < epoch[0] * packets_per_row; packet += unsigned(kernel::workgroup::count.x)) {
    unsigned row = packet / packets_per_row;
    unsigned column = (packet % packets_per_row) * feed_threads + lane;
    Size at = Size(row) * (2 * feed_width) + column;
    float gate = float(gate_up[at]);
    output[Size(row) * feed_width + column] = BFloat((gate / (1.0f + approximate::expf(-gate))) * float(gate_up[at + feed_width]));
  }
}
