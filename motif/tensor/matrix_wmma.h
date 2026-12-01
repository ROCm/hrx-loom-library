// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/fragment.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>
#include <stdfloat>

// Register operands and results of the dense 16x16x16 wave32 contraction.
// The linked layout template supplies the physical lane geometry.
namespace tensor::matrix::wave32 {
namespace fragment = loom::vector::fragment;

using BFloat16x16 = std::bfloat16_t __attribute__((ext_vector_type(16)));
using BFloat16x8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using Float16x16 = std::float16_t __attribute__((ext_vector_type(16)));
using Float16x8 = std::float16_t __attribute__((ext_vector_type(8)));
using Accumulator = float __attribute__((ext_vector_type(8)));

struct Layout {
  // Half-width elements held in each native input register fragment.
  loom::type::index operand_elements;
  // Logical rows between successive FP32 elements of one lane.
  loom::type::index element_stride;
  // Logical rows between the two 16-lane halves of the wave.
  loom::type::index half_stride;
};

LOOM_TEMPLATE_DECL("tensor.matrix.wmma16.wave32.layout") Layout layout();

// Distance between successive accumulator values within a lane's result column.
LOOM_INLINE static unsigned row_stride() { return static_cast<long long>(layout().element_stride); }

LOOM_INLINE static unsigned row(unsigned first, unsigned half, unsigned element) {
  Layout geometry = layout();
  unsigned element_stride = static_cast<long long>(geometry.element_stride);
  unsigned half_stride = static_cast<long long>(geometry.half_stride);
  return first + element * element_stride + half * half_stride;
}

LOOM_INLINE static bool split_k() { return static_cast<long long>(layout().operand_elements) == 8; }

namespace detail {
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
}  // namespace detail

LOOM_INLINE static BFloat16x16 load_operand(const BFloat16x16* row) { return detail::load_operand<BFloat16x16, BFloat16x8>(row); }
LOOM_INLINE static Float16x16 load_operand(const Float16x16* row) { return detail::load_operand<Float16x16, Float16x8>(row); }

// Rounds an accumulator tile to BF16 and rearranges its elements into the
// left operand of the next matrix product. The logical tile stays in registers.
LOOM_INLINE static BFloat16x16 repack_lhs(Accumulator value) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  auto result = fragment::attach<fragment::role::result>(value, tile);
  if (split_k()) {
    auto half = fragment::repack<fragment::role::lhs, BFloat16x8>(result, tile);
    return loom::vector::concat<0, BFloat16x16>(half, half);
  }
  return fragment::repack<fragment::role::lhs, BFloat16x16>(result, tile);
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

template <class Packet>
struct OperandPair {
  // Matrix operand containing the rounded leading term.
  Packet primary;
  // Matrix operand containing the rounded error of the leading term.
  Packet remainder;
};

// Subtract the already rounded BF16 term in F32 accumulator order, before
// rearranging the correction for a matrix operand or writing it to memory.
[[loom::symbol("tensor.matrix.wmma16.wave32.bf16_remainder"), loom::pure]] Accumulator bf16_remainder(Accumulator values, BFloat16x8 primary);

// Preserve the BF16 rounding error for a second value contraction. Each tile
// stays in registers. Apply the primary product before adding the remainder.
LOOM_INLINE static OperandPair<BFloat16x16> repack_lhs_pair(Accumulator values) {
  auto primary = repack_lhs(values);
  auto rounded = loom::convert<BFloat16x8>(values);
  return {primary, repack_lhs(bf16_remainder(values, rounded))};
}

LOOM_INLINE static OperandPair<BFloat16x16> repack_rhs_pair(Accumulator values) {
  auto rounded = loom::convert<BFloat16x8>(values);
  auto primary = repack_rhs<BFloat16x16>(rounded);
  auto remainder = loom::convert<BFloat16x8>(bf16_remainder(values, rounded));
  return {primary, repack_rhs<BFloat16x16>(remainder)};
}

// Both operands already have the element type, width, and K interval expected
// by the native instruction on this wave.
template <class NativeOperand>
LOOM_INLINE static Accumulator multiply_native(NativeOperand left, NativeOperand right, Accumulator prior) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  auto a = fragment::attach<fragment::role::lhs>(left, tile);
  auto b = fragment::attach<fragment::role::rhs>(right, tile);
  auto c = fragment::attach<fragment::role::init>(prior, tile);
  return loom::vector::mma(a, b, c);
}

namespace detail {
template <class Part, class Packet>
LOOM_INLINE static Part half_operand(Packet value) {
  return loom::kernel::subgroup::lane_id() < 16 ? loom::vector::slice<Part>(value, 0u) : loom::vector::slice<Part>(value, 8u);
}

template <class Part, class Packet>
LOOM_INLINE static Accumulator multiply(Packet left, Packet right, Accumulator prior) {
  if (split_k()) return multiply_native(half_operand<Part>(left), half_operand<Part>(right), prior);
  return multiply_native(left, right, prior);
}
}  // namespace detail

// Each packet represents a logical K16 row or column. Its C++ element type
// is also the input type of the native instruction.
LOOM_INLINE static Accumulator multiply(BFloat16x16 left, BFloat16x16 right, Accumulator prior) {
  return detail::multiply<BFloat16x8>(left, right, prior);
}

LOOM_INLINE static Accumulator multiply(Float16x16 left, Float16x16 right, Accumulator prior) {
  return detail::multiply<Float16x8>(left, right, prior);
}

}  // namespace tensor::matrix::wave32
