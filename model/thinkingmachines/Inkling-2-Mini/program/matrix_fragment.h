// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/fragment.h>
#include <loomcxx/kernel.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>
#include <stdfloat>

namespace inkling::matrix {
namespace fragment = loom::vector::fragment;

using Index = loom::type::index;
using BFloat = std::bfloat16_t;
using Operand = BFloat __attribute__((ext_vector_type(16)));
using HalfOperand = BFloat __attribute__((ext_vector_type(8)));
using Accumulator = float __attribute__((ext_vector_type(8)));

struct Layout {
  // BF16 elements held in each native input register fragment.
  Index operand_elements;
  // Logical rows between successive FP32 elements of one lane.
  Index element_stride;
  // Logical rows between the two 16-lane halves of the wave.
  Index half_stride;
};

LOOM_TEMPLATE_DECL("tensor.matrix.wmma16.wave32.layout") Layout layout();

LOOM_INLINE static unsigned word(Index value) { return unsigned(static_cast<long long>(value)); }

LOOM_INLINE static unsigned row(unsigned first, unsigned half, unsigned element) {
  Layout geometry = layout();
  return first + element * word(geometry.element_stride) + half * word(geometry.half_stride);
}

LOOM_INLINE static HalfOperand half_operand(Operand value) {
  return loom::kernel::subgroup::lane_id() < 16 ? loom::vector::slice<HalfOperand>(value, 0u) : loom::vector::slice<HalfOperand>(value, 8u);
}

template <class NativeOperand>
LOOM_INLINE static Accumulator multiply_native(NativeOperand left, NativeOperand right, Accumulator prior) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  auto a = fragment::attach<fragment::role::lhs>(left, tile);
  auto b = fragment::attach<fragment::role::rhs>(right, tile);
  auto c = fragment::attach<fragment::role::init>(prior, tile);
  return loom::vector::mma(a, b, c);
}

// Inputs are complete K16 rows/columns. Some wave32 operands distribute K
// across half-waves; the accumulator always has eight FP32 elements per lane.
LOOM_INLINE static Accumulator multiply(Operand left, Operand right, Accumulator prior) {
  if (word(layout().operand_elements) == 8) return multiply_native(half_operand(left), half_operand(right), prior);
  return multiply_native(left, right, prior);
}

}  // namespace inkling::matrix
