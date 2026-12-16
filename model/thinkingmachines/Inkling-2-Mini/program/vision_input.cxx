// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "vision_input.h"

namespace inkling::vision {

unsigned admitted_rows(unsigned width, unsigned height) {
  unsigned rows = merged_axis(width) * merged_axis(height);
  return rows <= maximum_rows ? rows : 0;
}

// The native still-image inspector applies these bounds before decoding.
// Padding and display orientation are resolved independently for each image.
struct Limits {
  // Maximum number of images in one request.
  long long images;
  // Maximum compressed bytes for a single image.
  long long compressed_bytes;
  // Maximum encoded width in pixels.
  long long width;
  // Maximum encoded height in pixels.
  long long height;
  // Maximum decoded pixels in a single plane.
  long long pixels;
};

[[loom::symbol("inkling.vision.input_limits")]] Limits input_limits() {
  constexpr unsigned maximum_side = maximum_rows * merged_side;
  return {8, 2 * 1024 * 1024, maximum_side, maximum_side, maximum_side * merged_side};
}

}  // namespace inkling::vision
