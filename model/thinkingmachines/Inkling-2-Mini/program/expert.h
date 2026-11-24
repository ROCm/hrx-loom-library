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

// Both projections round to BF16 before applying the trained gate and up caps.
LOOM_INLINE static float clipped_swiglu(float gate, float up) {
  float sigmoid = 1.0f / (1.0f + approx::expf(-gate));
  float g = 4.0f * approx::tanhf(gate * 0.25f);
  float u = 25.0f * approx::tanhf(up * 0.04f);
  return (g * sigmoid) * u;
}
}  // namespace inkling::expert
