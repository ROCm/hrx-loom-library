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

// The first layer already has its residual. Subsequent layers round the
// residual addition to BF16 before using those same values in the RMS.
[[loom::kernel(row_grid<1, hidden_threads>)]] void inkling_draft_add_norm(const unsigned* epoch, bool add, const BFloat* base, const BFloat* update, const float* gamma, BFloat* hidden, BFloat* normalized) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    float values[hidden_width / hidden_threads];
    float squares = 0.0f;
    [[loom::unroll]] for (unsigned i = 0; i < hidden_width / hidden_threads; ++i) {
      Size at = Size(row) * hidden_width + i * hidden_threads + lane;
      float value = float(base[at]);
      if (add) value = float(BFloat(value + float(update[at])));
      values[i] = value;
      squares += value * value;
      hidden[at] = BFloat(value);
    }
    float gain = approximate::rsqrtf(kernel::workgroup::reduce::addf(squares) / float(hidden_width) + 1.e-6f);
    [[loom::unroll]] for (unsigned i = 0; i < hidden_width / hidden_threads; ++i) {
      unsigned column = i * hidden_threads + lane;
      normalized[Size(row) * hidden_width + column] = BFloat(values[i] * gain * gamma[column]);
    }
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
