// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace vision::position {
struct Axis {
  // Lower trained sample after clamping at the table border.
  unsigned lower;
  // Upper trained sample, equal to lower at the last table entry.
  unsigned upper;
  // Weight assigned to the upper sample.
  float fraction;
};

// Map an output patch center to a learned axis with half-pixel interpolation.
// Both extents are positive. The two axes may have different table sizes.
[[loom::inline]] static Axis axis(unsigned patch, unsigned patches, unsigned trained) {
  float position = (float(patch) + 0.5f) * (float(trained) / float(patches)) - 0.5f;
  float last = float(trained - 1);
  position = position < 0.0f ? 0.0f : position > last ? last : position;
  unsigned lower = unsigned(position);
  return {lower, lower + unsigned(lower + 1 < trained), position - float(lower)};
}

// The channel pointer addresses one component of table[0][0]. The caller
// computes the axes once per patch and selects the checkpoint's grid order.
[[loom::inline]] static float sample(const float* channel, unsigned columns, unsigned channels, Axis x, Axis y) {
  const float* first = channel + y.lower * columns * channels;
  const float* second = channel + y.upper * columns * channels;
  float top = (1.0f - x.fraction) * first[x.lower * channels] + x.fraction * first[x.upper * channels];
  float bottom = (1.0f - x.fraction) * second[x.lower * channels] + x.fraction * second[x.upper * channels];
  return (1.0f - y.fraction) * top + y.fraction * bottom;
}
}  // namespace vision::position
