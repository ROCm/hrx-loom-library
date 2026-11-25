// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "vision_geometry.h"
#include "motif/vision/pixels.h"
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

[[loom::inline]] static float position(unsigned patch, unsigned extent) {
  float value = (float(patch) + 0.5f) * (32.0f / float(extent)) - 0.5f;
  return value < 0.0f ? 0.0f : value > 31.0f ? 31.0f : value;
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
      float x = position((row - 1) % columns, columns), y = position((row - 1) / columns, height);
      unsigned x0 = unsigned(x), y0 = unsigned(y);
      unsigned x1 = x0 < 31 ? x0 + 1 : x0, y1 = y0 < 31 ? y0 + 1 : y0;
      float dx = x - float(x0), dy = y - float(y0);
      for (unsigned channel = kernel::workitem::id.x; channel < 1024; channel += 128) {
        const float* p = positions + channel;
        float top = (1.0f - dx) * p[(y0 * 32 + x0) * 1024] + dx * p[(y0 * 32 + x1) * 1024];
        float bottom = (1.0f - dx) * p[(y1 * 32 + x0) * 1024] + dx * p[(y1 * 32 + x1) * 1024];
        output[row * 1024 + channel] += (1.0f - dy) * top + dy * bottom;
      }
    }
  }
}
