// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"

namespace k = loom::kernel;

// Each source sample appears once in the half-precision staging buffer, independently of dilation.
extern "C" [[loom::kernel(fish::linear_grid)]] void fish_conv_pack(const float* input, const unsigned* members, const float* history, _Float16* packed, const unsigned* cohort, unsigned frames, unsigned width, unsigned retained, unsigned input_rate, unsigned slot_stride) {
  unsigned stride = frames + retained;
  unsigned count = cohort[0] * stride * width;
  unsigned group = k::workgroup::id.x;
  unsigned groups = k::workgroup::count.x;
  for (unsigned i = group * 64 + k::workitem::id.x; i < count; i += groups * 64) {
    unsigned row = i / width;
    unsigned frame = row % stride;
    unsigned member = row / stride;
    unsigned channel = i % width;
    float value = 0;
    if (frame >= retained) {
      value = input[(member * frames + frame - retained) * width + channel];
    } else {
      unsigned position = members[member * 2 + 1] * input_rate;
      unsigned delta = retained - frame;
      if (position >= delta) {
        unsigned slot = (position - delta) % retained;
        value = history[members[member * 2] * slot_stride + slot * width + channel];
      }
    }
    packed[i] = static_cast<_Float16>(value);
  }
}

extern "C" [[loom::kernel(fish::linear_grid)]] void fish_conv_bias(float* output, const float* bias, const unsigned* cohort, unsigned elements_per_row, unsigned width) {
  unsigned count = cohort[0] * elements_per_row;
  for (unsigned i = k::workgroup::id.x * 64 + k::workitem::id.x; i < count; i += k::workgroup::count.x * 64) {
    output[i] += bias[i % width];
  }
}
