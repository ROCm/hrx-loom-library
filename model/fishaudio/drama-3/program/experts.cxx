// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace m = loom::scalar;
namespace {
constexpr unsigned threads = 64;
constexpr unsigned selected = 8;
constexpr unsigned hidden = 2048;
}  // namespace

extern "C" [[loom::kernel(fish::row_panels), loom::fastmath]]
void fish_expert_mix(const float* residual, const float* routed, const float* weights,
    const float* shared, const float* shared_gate, float* output) {
  unsigned row = k::workgroup::id.y;
  unsigned first = k::workgroup::id.x * threads + k::workitem::id.x;
  for (unsigned c = first; c < hidden; c += k::workgroup::count.x * threads) {
    unsigned at = row * hidden + c;
    float sum = 0.0f;
    [[loom::unroll]] for (unsigned rank = 0; rank < selected; ++rank)
      sum += weights[row * selected + rank] * routed[(row * selected + rank) * hidden + c];
    output[at] = residual[at] + (sum + m::approximate::logisticf(shared_gate[row]) * shared[at]);
  }
}
