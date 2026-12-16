// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace vision::position {
enum class Padding { border, zeros };

struct Axis {
  // Lower trained sample after clamping at the table border.
  unsigned lower;
  // Upper trained sample, equal to lower at the last table entry.
  unsigned upper;
  // Weight contributed by the lower table entry.
  float lower_weight;
  // Weight contributed by the upper table entry.
  float upper_weight;
};

// Map an output patch center to a learned axis with half-pixel interpolation.
// Both extents are positive. The two axes may have different table sizes.
template <Padding padding = Padding::border>
[[loom::inline]] static Axis axis(unsigned patch, unsigned patches, unsigned trained) {
  float position = (float(patch) + 0.5f) * (float(trained) / float(patches)) - 0.5f;
  float last = float(trained - 1);
  float bounded = position < 0.0f ? 0.0f : position > last ? last : position;
  unsigned lower = unsigned(bounded);
  float upper_weight = bounded - float(lower);
  float lower_weight = 1.0f - upper_weight;
  if constexpr (padding == Padding::zeros) {
    // Patch centers can lie up to half a cell outside the trained grid.
    // Only the in-bounds tap contributes at those centers.
    lower_weight -= position < bounded ? bounded - position : position - bounded;
  }
  return {lower, lower + unsigned(lower + 1 < trained), lower_weight, upper_weight};
}

// The channel pointer addresses one component of table[0][0]. The caller
// computes the axes once per patch and selects the checkpoint's grid order.
[[loom::inline]] static float sample(const float* channel, unsigned columns, unsigned channels, Axis x, Axis y) {
  const float* first = channel + y.lower * columns * channels;
  const float* second = channel + y.upper * columns * channels;
  float top = x.lower_weight * first[x.lower * channels] + x.upper_weight * first[x.upper * channels];
  float bottom = x.lower_weight * second[x.lower * channels] + x.upper_weight * second[x.upper * channels];
  return y.lower_weight * top + y.upper_weight * bottom;
}
}  // namespace vision::position
