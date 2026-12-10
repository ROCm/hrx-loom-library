// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace vision::pixel {
struct Strides {
  // Encoded pixel index of the display's top-left corner.
  int origin;
  // Signed pixel displacement per display column.
  int column;
  // Signed pixel displacement per display row.
  int row;
};

[[loom::symbol("vision.pixel.layout")]] unsigned layout(unsigned orientation, unsigned channels);
[[loom::symbol("vision.pixel.strides")]] Strides strides(unsigned layout, unsigned width, unsigned height);
[[loom::symbol("vision.pixel.composite")]] unsigned composite(unsigned foreground, unsigned alpha, unsigned background);
}  // namespace vision::pixel
