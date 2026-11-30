// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "attention_history.h"
#include "motif/tensor/matrix_wmma.h"

namespace inkling::attention {
namespace matrix = tensor::matrix::wave32;

using BFloat = std::bfloat16_t;
using Operand = matrix::BFloat16x16;
using Float16 = float __attribute__((ext_vector_type(16)));
using ValueRow = std::float16_t __attribute__((ext_vector_type(16)));
using ValueWords = unsigned short __attribute__((ext_vector_type(16)));
using KeyPacket = signed char __attribute__((ext_vector_type(16)));
using ValuePacket = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(16)));

using ValueHalf = std::float16_t __attribute__((ext_vector_type(8)));
using ValueHalfPacket = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(8)));

// One workgroup stages 16 positions with eight K16 packets per position.
// Rotating the position by the packet number distributes matrix reads across
// banks. Each plane carries one half of every operand.
namespace key_tile {
constexpr unsigned entries = 8 * 16;

LOOM_INLINE static unsigned index(unsigned packet, unsigned position) {
  return packet * 16 + (position + packet) % 16;
}

LOOM_INLINE static void store(matrix::BFloat16x8* low, matrix::BFloat16x8* high, unsigned at, Operand value) {
  low[at] = loom::vector::slice<matrix::BFloat16x8>(value, 0u);
  high[at] = loom::vector::slice<matrix::BFloat16x8>(value, 8u);
}

LOOM_INLINE static Operand load(const matrix::BFloat16x8* low, const matrix::BFloat16x8* high, unsigned packet, unsigned position) {
  unsigned at = index(packet, position);
  return loom::vector::concat<0, Operand>(low[at], high[at]);
}
}  // namespace key_tile

LOOM_INLINE static Operand page_keys(bool compact, const BFloat* base, unsigned packet, unsigned time) {
  if (!compact) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    return *reinterpret_cast<const Operand*>(page.keys[packet][time]);
  }
  const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
  auto codes = *reinterpret_cast<const KeyPacket*>(page.keys[packet][time]);
  return loom::convert<Operand>(loom::convert<Float16>(codes) * float(page.key_scales[time]));
}

// E4M3FN and FP16 share the ordering of their exponent and fraction fields.
// Aligning the three fraction bits yields the E4M3FN value divided by 256,
// including subnormals and signed zero. Magnitude 127 is the reserved NaN.
template <class Result, class Words, class Bytes, class Pairs, class Codes>
LOOM_INLINE static Result scaled_half_values(Codes codes) {
  // Four E4M3FN codes per word. Removing their sign bits before incrementing
  // makes the carry into bit seven identify each reserved NaN independently.
  Words bits = __builtin_bit_cast(Words, codes);
  Words magnitude = bits & 0x7f7f7f7fu;
  Words nan = ((magnitude + 0x01010101u) & 0x80808080u) >> 1;
  Words high = (bits & 0x80808080u) | ((bits >> 1) & 0x3f3f3f3fu) | nan;
  Words low = (bits << 7) & 0x80808080u;
  auto bytes = loom::vector::interleave<0, Pairs>(__builtin_bit_cast(Bytes, low), __builtin_bit_cast(Bytes, high));
  return __builtin_bit_cast(Result, bytes);
}

LOOM_INLINE static ValueRow decode_values(ValuePacket codes, float gain) {
  using Words = unsigned __attribute__((ext_vector_type(4)));
  using Bytes = unsigned char __attribute__((ext_vector_type(16)));
  using Pairs = unsigned char __attribute__((ext_vector_type(32)));
  return scaled_half_values<ValueRow, Words, Bytes, Pairs>(codes) * std::float16_t(gain * (256.f / history::value_gain));
}

LOOM_INLINE static ValueHalf decode_half_values(ValueHalfPacket codes, float gain) {
  using Words = unsigned __attribute__((ext_vector_type(2)));
  using Bytes = unsigned char __attribute__((ext_vector_type(8)));
  using Pairs = unsigned char __attribute__((ext_vector_type(16)));
  return scaled_half_values<ValueHalf, Words, Bytes, Pairs>(codes) * std::float16_t(gain * (256.f / history::value_gain));
}

// Shared memory holds the sixteen native 16-bit matrix operands, including
// their original BF16 exponent range in the BF16 specialization.
LOOM_INLINE static ValueWords page_values(bool compact, const BFloat* base, unsigned channel, float gain) {
  if (!compact) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    return *reinterpret_cast<const ValueWords*>(page.values[channel]);
  }
  const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
  auto codes = *reinterpret_cast<const ValuePacket*>(page.values[channel]);
  return __builtin_bit_cast(ValueWords, decode_values(codes, gain));
}

// Only the last, partly retained page needs sixteen channels at one time.
// Complete pages load each transposed value packet in one read.
LOOM_INLINE static Operand tail_values(bool compact, const BFloat* base, unsigned packet, unsigned time) {
  if (!compact) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    Operand values{};
    [[loom::unroll]] for (unsigned i = 0; i < 16; ++i) values[i] = page.values[packet * 16 + i][time];
    return values;
  }
  const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
  ValuePacket codes{};
  [[loom::unroll]] for (unsigned i = 0; i < 16; ++i) codes[i] = page.values[packet * 16 + i][time];
  return loom::convert<Operand>(decode_values(codes, 1.f));
}

}  // namespace inkling::attention
