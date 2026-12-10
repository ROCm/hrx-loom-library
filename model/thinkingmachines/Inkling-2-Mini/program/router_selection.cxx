// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert.h"
#include "motif/tensor/argmax.h"

#include <loomcxx/kernel.h>

namespace kernel = loom::kernel;
using inkling::expert::choices;
using inkling::expert::experts;
constexpr float route_scale = 8.0f;

static kernel::configuration selection_grid(unsigned rows, unsigned compute_units) {
  unsigned groups = 4 * compute_units;
  return {{rows < groups ? rows : groups, 1, 1}, {experts, 1, 1}};
}

[[loom::kernel(selection_grid)]] void inkling_route(const unsigned* epoch, const float* logits, const float* bias, unsigned* ids, float* gains) {
  unsigned expert = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    float probability = 1.0f / (1.0f + loom::scalar::approximate::expf(-logits[row * experts + expert]));
    float rank = probability + bias[expert];
    unsigned slot = choices;
    for (unsigned choice = 0; choice < choices; ++choice) {
      unsigned winner = selection::workgroup_argmax(rank, expert).id;
      if (winner == expert) {
        ids[row * choices + choice] = expert;
        slot = choice;
        rank = -loom::infinity();
      }
    }
    // The learned correction influences membership and order. The mixture
    // uses the original sigmoid probabilities of the selected experts.
    float sum = kernel::workgroup::reduce::addf(slot < choices ? probability : 0.0f);
    if (slot < choices) gains[row * choices + slot] = probability * (route_scale / (sum + 1.0e-20f));
  }
}
