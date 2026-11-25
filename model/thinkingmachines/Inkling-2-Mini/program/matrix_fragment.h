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
  // Half-width elements held in each native input register fragment.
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

LOOM_INLINE static bool split_k() { return word(layout().operand_elements) == 8; }

// Produces a lane operand for multiply from a logical K16 row. Each lane
// reads only its native K portion. On split-K layouts the fixed C++ carrier
// repeats that portion so either physical half selects the same payload.
template <class Packet, class Part>
LOOM_INLINE static Packet load_operand(const Packet* row) {
  if (split_k()) {
    Part half = reinterpret_cast<const Part*>(row)[loom::kernel::subgroup::lane_id() / 16];
    return loom::vector::concat<0, Packet>(half, half);
  }
  return *row;
}

LOOM_INLINE static Operand load_operand(const Operand* row) { return load_operand<Operand, HalfOperand>(row); }

// Rounds an accumulator tile to BF16 and rearranges its elements into the
// left operand of the next matrix product. The logical tile stays in registers.
LOOM_INLINE static Operand repack_lhs(Accumulator value) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  auto result = fragment::attach<fragment::role::result>(value, tile);
  if (split_k()) {
    auto half = fragment::repack<fragment::role::lhs, HalfOperand>(result, tile);
    return loom::vector::concat<0, Operand>(half, half);
  }
  return fragment::repack<fragment::role::lhs, Operand>(result, tile);
}

// Convert matrix result columns into the K interval consumed by a right
// operand. Interleaved result rows use the partner half-wave to restore
// K order. Contiguous rows are already in native right-operand order.
template <class Packet, class Part>
LOOM_INLINE static Packet repack_rhs(Part local) {
  if (split_k()) return loom::vector::concat<0, Packet>(local, local);
  Part partner = loom::kernel::subgroup::shuffle_xor(local, 16u, 32u).value;
  bool upper = loom::kernel::subgroup::lane_id() >= 16;
  return loom::vector::interleave<0, Packet>(upper ? partner : local, upper ? local : partner);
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
  if (split_k()) return multiply_native(half_operand(left), half_operand(right), prior);
  return multiply_native(left, right, prior);
}

}  // namespace inkling::matrix
