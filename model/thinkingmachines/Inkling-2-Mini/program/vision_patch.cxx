// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "vision_geometry.h"
#include "motif/vision/pixels.h"
#include "motif/vision/position_grid.h"
#include <stdfloat>

namespace kernel = loom::kernel;
using inkling::vision::Byte;
using inkling::vision::patch_axis;
using inkling::vision::image_plane;
using Half = std::float16_t;

static kernel::configuration patch_rows(unsigned rows, unsigned units) {
  unsigned capacity = units * 4;
  return {{rows < capacity ? rows : capacity, 1, 1}, {128, 1, 1}};
}

[[loom::kernel(patch_rows)]] void inkling_vision_patch_pixels(const Byte* batch, Half* normalized) {
  auto image = image_plane(batch);
  auto strides = vision::pixel::strides(vision::pixel::layout(image.orientation, image.channels), image.width, image.height);
  unsigned columns = patch_axis(image.width);
  unsigned rows = 1 + columns * patch_axis(image.height);
  for (unsigned row = kernel::workgroup::id.x; row < rows; row += unsigned(kernel::workgroup::count.x)) {
    for (unsigned i = kernel::workitem::id.x; i < 1200; i += 128) {
      float value = 0.0f;
      if (row) {
        unsigned x = (row - 1) % columns * 20 + i % 20;
        unsigned y = (row - 1) / columns * 20 + i % 400 / 20;
        // The trained processor fills pad pixels with -1 before normalization.
        float pixel = -1.0f;
        if (x < image.width && y < image.height) {
          unsigned base = unsigned(strides.origin + int(x) * strides.column + int(y) * strides.row) * image.channels;
          unsigned color = image.pixels[base + i / 400];
          if (image.channels == 4) {
            // Inkling's trained processor uses an 8-pixel checkerboard in display coordinates.
            unsigned background = ((x / 8) ^ (y / 8)) & 1 ? 153 : 204;
            color = vision::pixel::composite(color, image.pixels[base + 3], background);
          }
          pixel = float(color);
        }
        value = (pixel - 127.5f) / 127.5f;
      }
      normalized[row * 1200 + i] = Half(value);
    }
  }
}

// The first row has its own learned class and position embeddings. Patch rows
// interpolate the trained 32x32 position grid at their own pixel centers.
[[loom::kernel(patch_rows)]] void inkling_vision_patch_position(const Byte* batch, const float* positions, const float* class_embedding, const float* class_position, float* output) {
  auto image = image_plane(batch);
  unsigned columns = patch_axis(image.width), height = patch_axis(image.height);
  unsigned rows = 1 + columns * height;
  for (unsigned row = kernel::workgroup::id.x; row < rows; row += unsigned(kernel::workgroup::count.x)) {
    if (!row) {
      for (unsigned channel = kernel::workitem::id.x; channel < 1024; channel += 128)
        output[channel] = class_embedding[channel] + class_position[channel];
    } else {
      auto x = vision::position::axis((row - 1) % columns, columns, 32);
      auto y = vision::position::axis((row - 1) / columns, height, 32);
      for (unsigned channel = kernel::workitem::id.x; channel < 1024; channel += 128)
        output[row * 1024 + channel] += vision::position::sample(positions + channel, 32, 1024, x, y);
    }
  }
}
