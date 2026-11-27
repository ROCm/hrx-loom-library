// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace softmax {
struct Scales {
  // Peak shared by the two incoming distributions.
  float peak;
  // Multiplier for the mass and numerator of the first input.
  float prior;
  // Multiplier for the mass and numerator of the second input.
  float incoming;
};

// A finite peak can absorb an empty peer with a peak of negative infinity.
[[loom::symbol("softmax.rescale_f32"), loom::pure]] Scales rescale(float prior_peak, float incoming_peak);
}  // namespace softmax
