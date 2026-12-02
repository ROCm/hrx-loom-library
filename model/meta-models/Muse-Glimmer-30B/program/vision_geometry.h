// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace muse::vision {
struct Window {
  // First patch in the contiguous attention window.
  unsigned first;
  // Exclusive end of the window, including live border patches.
  unsigned end;
  // Left edge in raster patch columns.
  unsigned x;
  // Top edge in raster patch rows.
  unsigned y;
  // Number of raster columns in this window.
  unsigned width;
};

// Physical patch rows visit 32x32 windows in reading order, and then rows
// inside each window. Clipped windows occupy exactly their live area.
[[loom::inline]] static Window window(unsigned patch, unsigned columns, unsigned rows) {
  unsigned top = patch / (32 * columns) * 32;
  unsigned height = rows - top < 32 ? rows - top : 32;
  unsigned offset = patch - top * columns;
  unsigned left = offset / (height * 32) * 32;
  unsigned width = columns - left < 32 ? columns - left : 32;
  unsigned first = top * columns + left * height;
  return {first, first + height * width, left, top, width};
}
}  // namespace muse::vision
