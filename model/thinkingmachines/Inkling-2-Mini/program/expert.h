// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/math.h>

namespace inkling::expert {
namespace approx = loom::scalar::approximate;

constexpr unsigned experts = 128;
constexpr unsigned choices = 8;
constexpr unsigned hidden = 2304;
constexpr unsigned intermediate = 1152;

namespace publisher {
// NVFP4 normalizes each activation row to this range before choosing its
// sixteen-channel E4M3 scales. The projection restores the row factor.
constexpr float activation_range = 1536.0f;

// One FP32 row peak, then two E2M1 payload words and a scale per block.
constexpr unsigned packed_row_words(unsigned channels) { return 1 + 3 * (channels / 16); }
}  // namespace publisher

// Both projections round to BF16 before applying the trained gate and up caps.
LOOM_INLINE static float clipped_swiglu(float gate, float up) {
  float sigmoid = 1.0f / (1.0f + approx::expf(-gate));
  float g = 4.0f * approx::tanhf(gate * 0.25f);
  float u = 25.0f * approx::tanhf(up * 0.04f);
  return (g * sigmoid) * u;
}
}  // namespace inkling::expert
