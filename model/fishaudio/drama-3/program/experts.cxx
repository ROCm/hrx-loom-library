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

// One subgroup ranks the entire row on wave32 and wave64 machines. A
// workgroup reduction covers the same 32 workers on narrower subgroup targets.
static inline fish::Configuration route_grid(unsigned rows, unsigned, unsigned) {
  return {{1, rows, 1}, {32, 1, 1}};
}

// Softmax is monotonic. Selecting on logits first and normalizing only the
// winners gives Fish's renormalized top eight without exposing middle rows.
extern "C" [[loom::kernel(route_grid), loom::fastmath]]
void fish_route(const float* logits, int* ids, float* weights) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  constexpr unsigned route_width = 32;
  bool one_subgroup = k::subgroup::size() >= route_width;
  float values[experts / route_width];
  [[loom::unroll]] for (unsigned j = 0; j < experts / route_width; ++j)
    values[j] = logits[row * experts + j * route_width + lane];
  float best_logit = 0.0f, mass = 0.0f, mine = 0.0f;
  [[loom::unroll]] for (unsigned rank = 0; rank < selected; ++rank) {
    float local = values[0];
    [[loom::unroll]] for (unsigned j = 1; j < experts / route_width; ++j)
      local = m::maximumf(local, values[j]);
    float score = one_subgroup ? k::subgroup::reduce::maximumf(local) : k::workgroup::reduce::maximumf(local);
    unsigned id = experts;
    [[loom::unroll]] for (unsigned j = 0; j < experts / route_width; ++j)
      if (values[j] == score && j * route_width + lane < id) id = j * route_width + lane;
    unsigned winner = one_subgroup ? k::subgroup::reduce::minui(id) : k::workgroup::reduce::minui(id);
    [[loom::unroll]] for (unsigned j = 0; j < experts / route_width; ++j)
      if (j * route_width + lane == winner) values[j] = -__builtin_inff();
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
