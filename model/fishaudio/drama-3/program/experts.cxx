// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace m = loom::scalar;
namespace {
constexpr unsigned threads = 64;
constexpr unsigned experts = 256;
constexpr unsigned selected = 8;
constexpr unsigned hidden = 2048;
}  // namespace
#define FISH_KERNEL(grid) extern "C" [[loom::kernel(fish::grid), loom::fastmath]]

// Softmax is monotonic. Selecting on logits first and normalizing only the
// winners gives Fish's renormalized top eight without exposing middle rows.
FISH_KERNEL(rows_xy) void fish_route(const float* logits, int* ids, float* weights) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  float values[experts / threads];
  [[loom::unroll]] for (unsigned j = 0; j < experts / threads; ++j)
    values[j] = logits[row * experts + j * threads + lane];
  float best_logit = 0.0f, mass = 0.0f, mine = 0.0f;
  [[loom::unroll]] for (unsigned rank = 0; rank < selected; ++rank) {
    float local = values[0];
    [[loom::unroll]] for (unsigned j = 1; j < experts / threads; ++j)
      local = m::maximumf(local, values[j]);
    float score = k::workgroup::reduce::maximumf(local);
    unsigned id = experts;
    [[loom::unroll]] for (unsigned j = 0; j < experts / threads; ++j)
      if (values[j] == score && j * threads + lane < id) id = j * threads + lane;
    unsigned winner = k::workgroup::reduce::minui(id);
    [[loom::unroll]] for (unsigned j = 0; j < experts / threads; ++j)
      if (j * threads + lane == winner) values[j] = -__builtin_inff();
    if (rank == 0) best_logit = score;
    float p = m::approximate::expf(score - best_logit);
    mass += p;
    if (lane == rank) {
      ids[row * selected + rank] = int(winner);
      mine = p;
    }
  }
  if (lane < selected) weights[row * selected + lane] = mine / mass;
}

FISH_KERNEL(row_panels) void fish_expert_mix(const float* residual, const float* routed, const float* weights,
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
#undef FISH_KERNEL
