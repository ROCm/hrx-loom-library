// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>

namespace vision::activation {
// A workgroup covers one contiguous row. The two reductions compute the
// centered variance in F32. Every lane must participate, including on tails.
template <unsigned Width, unsigned Threads>
[[loom::inline]] static void layer_norm(const float* input, const float* gain, const float* bias, float epsilon, float* output) {
  unsigned lane = loom::kernel::workitem::id.x;
  float sum = 0.0f, squares = 0.0f;
  for (unsigned channel = lane; channel < Width; channel += Threads) sum += input[channel];
  float mean = loom::kernel::workgroup::reduce::addf(sum) * (1.0f / Width);
  for (unsigned channel = lane; channel < Width; channel += Threads) {
    float centered = input[channel] - mean;
    squares += centered * centered;
  }
  float inverse = loom::scalar::approximate::rsqrtf(loom::kernel::workgroup::reduce::addf(squares) * (1.0f / Width) + epsilon);
  for (unsigned channel = lane; channel < Width; channel += Threads)
    output[channel] = (input[channel] - mean) * inverse * gain[channel] + bias[channel];
}

[[loom::inline]] static float gelu_erf(float x) {
  return 0.5f * x * (1.0f + loom::scalar::approximate::erff(x * 0.7071067811865475f));
}
}  // namespace vision::activation
