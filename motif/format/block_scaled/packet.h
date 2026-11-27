// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/encoding.h>
#include <loomcxx/numeric.h>
#include <loomcxx/vector.h>
#include <stdfloat>

namespace block_scaled {
using BFloat16x16 = std::bfloat16_t __attribute__((ext_vector_type(16)));
using E4M3x16 = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(16)));
using Nibbles16 = unsigned __attribute__((ext_vector_type(2)));
using ScaleWord = unsigned __attribute__((ext_vector_type(1)));

struct BlockScale {
  // The low byte carries the scale in the payload's scale encoding.
  ScaleWord scale;
};

// Sixteen consecutive E2M1 values share one E4M3 scale. Adjacent nibbles
// in the source are adjacent output lanes.
LOOM_INLINE static BFloat16x16 decode(Nibbles16 payload, unsigned scale) {
  using Float16x16 = std::float16_t __attribute__((ext_vector_type(16)));
  using Float32x16 = float __attribute__((ext_vector_type(16)));
  constexpr loom::encoding::f4e2m1 packet{
      .payload_elements = 16, .payload_registers = 2,
      .scale_format = loom::encoding::numeric_format::f8e4m3fn, .scale_group_elements = 16};
  // An E2M1 value times an E4M3 scale is exactly representable in F16.
  Float16x16 values = loom::vector::decode<Float16x16>(payload, loom::encoding::define<packet>(), BlockScale{ScaleWord{scale}});
  return loom::convert<BFloat16x16>(loom::convert<Float32x16>(values));
}

// An MXFP8 block supplies this same E8M0 scale to both sixteen-lane halves.
LOOM_INLINE static BFloat16x16 decode(E4M3x16 payload, unsigned scale) {
  constexpr loom::encoding::f8e4m3fn packet{.payload_elements = 16, .scale_group_elements = 16};
  return loom::vector::decode<BFloat16x16>(payload, loom::encoding::define<packet>(), BlockScale{ScaleWord{scale}});
}
}  // namespace block_scaled
