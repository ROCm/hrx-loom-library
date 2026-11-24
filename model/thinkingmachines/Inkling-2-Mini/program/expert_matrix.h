// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "expert.h"
#include "matrix_fragment.h"

#include <loomcxx/numeric.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace inkling::expert {
constexpr unsigned panel = 64;
constexpr unsigned stride = 72;

struct ActivationOrigin {
  // Input row after resolving the routed assignment.
  matrix::Index token;
  // First reduction channel in the packet.
  matrix::Index channel;
};

struct Products {
  // Gate or first down-projection tile.
  matrix::Accumulator first;
  // Up or adjacent down-projection tile when present.
  matrix::Accumulator second;
};

struct Assignments {
  // Live tokens in this epoch.
  unsigned rows;
  // Occupied slots in this expert's sorted list.
  unsigned count;
  // Packed token/choice indices in matrix row order.
  const unsigned* slots;
};

LOOM_INLINE static unsigned minimum(unsigned a, unsigned b) { return a < b ? a : b; }

LOOM_INLINE static Assignments assignments(const unsigned* epoch, const unsigned* plan, unsigned expert) {
  unsigned rows = epoch[0], count = plan[expert];
  loom::assume(rows > 0u);
  loom::assume(rows <= 1048576u);
  loom::assume(count <= rows);
  return {rows, count, plan + experts + expert * rows};
}

// All waves stage a complete tile. In a partial tile the spare producers repeat
// the final occupied row. Only occupied slots receive a result.
template <bool Gate, class Input>
LOOM_INLINE static matrix::Index input_row(Assignments routes, unsigned position, Input input) {
  unsigned slot = routes.slots[minimum(position, routes.count - 1)];
  loom::assume(slot < choices * routes.rows);
  matrix::Index token{Gate ? slot / choices : slot};
  matrix::Index bound = loom::view::dim<0>(input);
  loom::assume(loom::predicate::ge(token, 0));
  loom::assume(loom::predicate::lt(token, bound));
  return token;
}

LOOM_INLINE static void synchronize() {
  loom::kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
}

// Both formats produce one clipped gate/up column. A down projection produces
// one or two 64-column tiles according to the number of weight panels staged.
template <bool Gate, bool PairedDown, class Output>
LOOM_INLINE static void publish(Output output, Assignments routes, unsigned first, unsigned column, Products products) {
  auto primary = loom::convert<matrix::HalfOperand>(products.first);
  auto secondary = loom::convert<matrix::HalfOperand>(products.second);
  unsigned step = matrix::word(matrix::layout().element_stride);
  unsigned start = matrix::row(first, unsigned(loom::kernel::subgroup::lane_id()) / 16, 0);
  unsigned end = minimum(routes.count, start + 8 * step);
  for (unsigned i = start; i < end; i += step) {
    unsigned slot = routes.slots[i];
    loom::assume(slot < routes.rows * choices);
    unsigned element = (i - start) / step;
    if constexpr (Gate) {
      output[slot, column] = matrix::BFloat(clipped_swiglu(float(primary[element]), float(secondary[element])));
    } else {
      output[slot, column] = primary[element];
      if constexpr (PairedDown) output[slot, column + panel] = secondary[element];
    }
  }
}
}  // namespace inkling::expert
