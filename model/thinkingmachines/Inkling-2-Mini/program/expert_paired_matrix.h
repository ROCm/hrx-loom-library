// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "expert_matrix.h"

// Two right tiles reuse each left fragment across gate/up or adjacent down
// columns. Each wave covers up to 32 assignments and 16 columns per tile.
namespace inkling::expert::paired {
namespace fragment = loom::vector::fragment;
namespace kernel = loom::kernel;

struct Accumulators {
  // Products for the first sixteen routed assignments in this wave.
  Products first;
  // Products for the next sixteen assignments.
  Products second;
};

template <class Native>
LOOM_INLINE static Products dot(Native input, Native first, Native second, Products prior) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  return {
      loom::vector::mma(input, first, fragment::attach<fragment::role::init>(prior.first, tile)),
      loom::vector::mma(input, second, fragment::attach<fragment::role::init>(prior.second, tile)),
  };
}

template <bool SecondRows, class Native, class Input, class Right>
LOOM_INLINE static Accumulators accumulate(Input input, Right first, Right second, unsigned row, unsigned column, Accumulators sums) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  [[loom::unroll]] for (unsigned k = 0; k < panel; k += 16) {
    Native a = fragment::load<fragment::role::lhs, Native>(input, {row, k}, tile);
    Native b0 = fragment::load<fragment::role::rhs, Native>(first, {k, column}, tile);
    Native b1 = fragment::load<fragment::role::rhs, Native>(second, {k, column}, tile);
    sums.first = dot(a, b0, b1, sums.first);
    if constexpr (SecondRows) {
      Native next = fragment::load<fragment::role::lhs, Native>(input, {row + 16, k}, tile);
      sums.second = dot(next, b0, b1, sums.second);
    }
  }
  return sums;
}

template <bool SecondRows, class Input, class Right>
LOOM_INLINE static Accumulators consume(Input input, Right first, Right second, unsigned row, unsigned column, Accumulators sums) {
  if (matrix::split_k()) return accumulate<SecondRows, matrix::BFloat16x8>(input, first, second, row, column, sums);
  return accumulate<SecondRows, matrix::BFloat16x16>(input, first, second, row, column, sums);
}

// All waves rendezvous around each staged K64 panel. Tail waves can skip
// arithmetic once both weight tiles are visible, then join their producers.
template <class Input, class Right>
LOOM_INLINE static Accumulators contract(Input input, Right first, Right second, unsigned row, unsigned column, unsigned base, unsigned count, Accumulators sums) {
  synchronize();
  if (base + 16 < count) {
    sums = consume<true>(input, first, second, row, column, sums);
  } else if (base < count) {
    sums = consume<false>(input, first, second, row, column, sums);
  }
  synchronize();
  return sums;
}

static kernel::configuration gate_grid(bool matrix) { return {{matrix ? intermediate / panel : 0, experts, 1}, {256, 1, 1}}; }
static kernel::configuration down_grid(bool matrix) { return {{matrix ? hidden / (2 * panel) : 0, experts, 1}, {256, 1, 1}}; }
}  // namespace inkling::expert::paired
