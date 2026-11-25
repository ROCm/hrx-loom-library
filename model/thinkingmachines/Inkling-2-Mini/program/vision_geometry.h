// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>

namespace inkling::vision {
using Byte = unsigned char;

// The finite stage processes one still-image span at a time. The batch's
// first range locates the image request; its plane descriptor is relative
// to that request. RGB8 pixels are packed in encoded row-major order.
struct Plane {
  // Encoded RGB8 pixels.
  const Byte* pixels;
  // Encoded width in pixels.
  unsigned width;
  // Encoded height in pixels.
  unsigned height;
};

[[loom::inline]] static Plane rgb_plane(const Byte* batch) {
  const unsigned* ranges = reinterpret_cast<const unsigned*>(batch);
  const Byte* image = batch + ranges[0];
  const unsigned* header = reinterpret_cast<const unsigned*>(image);
  const unsigned* plane = reinterpret_cast<const unsigned*>(image + header[5]);
  return {image + plane[6], plane[1], plane[2]};
}

// A spatial merge consumes 2x2 patches of 20x20 pixels. Right and bottom
// padding is independent, preserving the trained row-major patch order.
[[loom::inline]] static unsigned patch_axis(unsigned pixels) {
  return ((pixels + 39) / 40) * 2;
}

[[loom::inline]] static unsigned encoder_rows(const unsigned* merged_rows) {
  return 4 * merged_rows[0] + 1;
}

// A workgroup owns 128 consecutive values, then advances by the physical grid.
static loom::kernel::configuration element_grid(unsigned values, unsigned units) {
  unsigned groups = (values + 127) / 128, limit = 4 * units;
  return {{groups < limit ? groups : limit, 1, 1}, {128, 1, 1}};
}

[[loom::inline]] static unsigned first_element() {
  return unsigned(loom::kernel::workgroup::id.x) * 128 + unsigned(loom::kernel::workitem::id.x);
}

[[loom::inline]] static unsigned element_stride() { return unsigned(loom::kernel::workgroup::count.x) * 128; }
}  // namespace inkling::vision
