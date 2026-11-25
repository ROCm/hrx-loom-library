// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "vision_input.h"
#include <loomcxx/kernel.h>

namespace inkling::vision {
using Byte = unsigned char;

// The finite stage processes one still-image span at a time. The batch's
// first range locates the image request; its plane descriptor is relative
// to that request. Pixels stay in encoded row-major order. Display geometry determines the patch grid.
struct Plane {
  // Encoded RGB8 or straight-alpha RGBA8 pixels.
  const Byte* pixels;
  // Display width in pixels.
  unsigned width;
  // Display height in pixels.
  unsigned height;
  // EXIF orientation of the encoded plane, in [1, 8].
  unsigned orientation;
  // Interleaved bytes per encoded pixel, either three or four.
  unsigned channels;
};

[[loom::inline]] static Plane image_plane(const Byte* batch) {
  const unsigned* ranges = reinterpret_cast<const unsigned*>(batch);
  const Byte* image = batch + ranges[0];
  const unsigned* header = reinterpret_cast<const unsigned*>(image);
  const unsigned* plane = reinterpret_cast<const unsigned*>(image + header[5]);
  return {image + plane[6], plane[3], plane[4], plane[5], plane[8]};
}

// A spatial merge consumes 2x2 patches of 20x20 pixels. Right and bottom
// padding is independent, preserving the trained row-major patch order.
[[loom::inline]] static unsigned patch_axis(unsigned pixels) {
  return 2 * merged_axis(pixels);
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
