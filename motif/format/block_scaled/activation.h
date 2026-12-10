// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <stdfloat>

namespace block_scaled {
namespace kernel = loom::kernel;
using E4M3 = loom::type::float8_e4m3fn_t;

// Each of 32 consecutive lanes supplies one BF16 value. The block scale
// is the smallest E8M0 power that fits the peak under E4M3's maximum of
// 448 (1.75 * 2^8). Compare positive BF16 encodings to preserve subnormals.
LOOM_INLINE static std::bfloat16_t round_mxfp8(std::bfloat16_t value) {
  unsigned bits = __builtin_bit_cast(unsigned short, value);
  unsigned magnitude = bits & 0x7fffu;
  unsigned peak = kernel::subgroup::reduce::maxui<32>(magnitude <= 0x7f80u ? magnitude : 0u);
  int scale = int(peak >> 7) - 8 + ((peak & 127u) > 96u);
  scale = peak == 0x7f80u ? 254 : scale < 0 ? 0 : scale;

  // Rounding directly on the BF16 significand keeps both signed zero
  // and tiny blocks on devices that flush subnormal FP32 arithmetic.
  int exponent = int(magnitude >> 7);
  if (exponent == 255) return value;
  unsigned significand = (magnitude & 127u) | (exponent ? 128u : 0u);
  int unit_exponent = exponent ? exponent : 1;
  // A normal E4M3 value retains four significant bits. At the bottom
  // of its grid the spacing stays fixed at 2^(scale - 127 - 9).
  int normal_drop = 28 - int(loom::scalar::ctlzi(significand));
  int subnormal_drop = scale - unit_exponent - 2;
  int drop = normal_drop > subnormal_drop ? normal_drop : subnormal_drop;
  if (drop <= 0) return value;
  unsigned rounded = 0;
  if (drop <= 8) {
    unsigned step = 1u << drop;
    unsigned bias = (step >> 1) - 1 + ((significand >> drop) & 1u);
    unsigned nearest = (significand + bias) & -step;
    if (nearest) rounded = magnitude - significand + nearest;
  }
  return __builtin_bit_cast(std::bfloat16_t, static_cast<unsigned short>((bits & 0x8000u) | rounded));
}

namespace nvfp4 {
struct RowScale {
  // Maps the original row to the range used for choosing block scales.
  float encoder;
  // Reciprocal used when mapping a value to E2M1.
  float decoder;
  // Multiplier used when evaluating the reconstructed value.
  float outer;
};

LOOM_INLINE static RowScale row_scale(float peak, float row_range) {
  float encoder = loom::scalar::minnumf(row_range / peak, 0x1.fffffep127f);
  return {encoder, 1.0f / encoder, peak * (1.0f / row_range)};
}

struct Code {
  // Signed E2M1 nibble for this lane.
  unsigned nibble;
  // E4M3 block scale shared by all sixteen lanes.
  unsigned scale;
};

namespace detail {
struct Candidate {
  // Code for this reconstruction.
  Code code;
  // Sum of absolute reconstruction errors for all sixteen lanes.
  float error;
};

LOOM_INLINE static Candidate candidate(float x, float block_peak, RowScale row, float reciprocal) {
  E4M3 encoded = loom::convert<E4M3>(loom::scalar::minnumf(448.0f, block_peak * (row.encoder * reciprocal)));
  float scale = float(encoded);
  float inverse = loom::scalar::minnumf(1.0f / (scale * row.decoder), 0x1.fffffep127f);
  float magnitude = loom::scalar::absf(x * inverse);
  // Alternating strict and inclusive midpoints round ties to even.
  unsigned code = magnitude <= .25f ? 0u : magnitude < .75f ? 1u : magnitude <= 1.25f ? 2u : magnitude < 1.75f ? 3u :
                  magnitude <= 2.5f ? 4u : magnitude < 3.5f ? 5u : magnitude <= 5.f ? 6u : 7u;
  float level = code < 5 ? float(code) * .5f : code == 5 ? 3.f : code == 6 ? 4.f : 6.f;
  unsigned sign = __builtin_bit_cast(unsigned, x) >> 31;
  float error = loom::scalar::absf(((sign ? -level : level) * scale) * row.outer - x);
  // The checkpoint sums adjacent pairs first. A different reduction order
  // can reverse a close scale decision.
  [[loom::unroll]] for (unsigned step = 0; step < 4; ++step) {
    error += kernel::subgroup::shuffle_xor(error, 1u << step, 16u).value;
  }
  return {{code | (sign << 3), __builtin_bit_cast(unsigned char, encoded)}, error};
}
}  // namespace detail

// Sixteen consecutive lanes each supply one value from a single block.
// Equal reconstruction errors select the scale based on six.
LOOM_INLINE static Code encode_four_six(float x, RowScale row) {
  float peak = kernel::subgroup::reduce::maxnumf<16>(loom::scalar::absf(x));
  auto six = detail::candidate(x, peak, row, 1.f / 6.f);
  auto four = detail::candidate(x, peak, row, .25f);
  return four.error < six.error ? four.code : six.code;
}
}  // namespace nvfp4
}  // namespace block_scaled
