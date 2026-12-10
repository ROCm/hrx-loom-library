// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/vision/activations.h"
#include "vision_geometry.h"

namespace kernel = loom::kernel;

static kernel::configuration row_grid(unsigned rows, unsigned units) {
  unsigned limit = 4 * units;
  return {{rows < limit ? rows : limit, 1, 1}, {64, 1, 1}};
}

// The first normalization reads raster order into windows. All block norms
// preserve window order. The final normalization writes raster order back
// for the adapter's spatial merge.
[[loom::kernel(row_grid)]] void muse_vision_norm(const unsigned* grid, unsigned order, const float* input, const float* gain, const float* bias, float* output) {
  unsigned columns = grid[0], height = grid[1], rows = columns * height;
  for (unsigned patch = kernel::workgroup::id.x; patch < rows; patch += unsigned(kernel::workgroup::count.x)) {
    unsigned from = patch, to = patch;
    if (order) {
      auto window = muse::vision::window(patch, columns, height);
      unsigned local = patch - window.first;
      unsigned raster = (window.y + local / window.width) * columns + window.x + local % window.width;
      if (order == 1) from = raster;
      else to = raster;
    }
    vision::activation::layer_norm<1536, 64>(input + from * 1536, gain, bias, 1.e-5f, output + to * 1536);
  }
}

static kernel::configuration element_grid(unsigned elements, unsigned units) {
  unsigned groups = (elements + 127) / 128, limit = 4 * units;
  return {{groups < limit ? groups : limit, 1, 1}, {128, 1, 1}};
}
[[loom::inline]] static unsigned first_element() { return unsigned(kernel::workgroup::id.x) * 128 + unsigned(kernel::workitem::id.x); }
[[loom::inline]] static unsigned element_stride() { return unsigned(kernel::workgroup::count.x) * 128; }

[[loom::kernel(element_grid)]] void muse_vision_residual(const unsigned* grid, float* hidden, const float* update) {
  unsigned elements = grid[0] * grid[1] * 1536;
  for (unsigned i = first_element(); i < elements; i += element_stride()) hidden[i] += update[i];
}

[[loom::kernel(element_grid)]] void muse_vision_gelu(const unsigned* grid, unsigned elements_per_patch, float* values) {
  unsigned elements = grid[0] * grid[1] * elements_per_patch;
  for (unsigned i = first_element(); i < elements; i += element_stride()) values[i] = vision::activation::gelu_erf(values[i]);
}

using Cell = float __attribute__((ext_vector_type(4)));

// The adapter packs the four spatial neighbors inside each channel. Adjacent
// lanes read adjacent channels, and each lane publishes one contiguous cell.
[[loom::kernel(element_grid)]] void muse_vision_merge(const unsigned* grid, const float* input, Cell* output) {
  unsigned columns = grid[0], width = columns / 2, rows = width * (grid[1] / 2);
  for (unsigned i = first_element(); i < rows * 1536; i += element_stride()) {
    unsigned row = i / 1536, channel = i % 1536;
    unsigned first = ((row / width) * columns + row % width) * 2;
    const float* a = input + first * 1536 + channel;
    const float* b = a + columns * 1536;
    output[i] = Cell{a[0], a[1536], b[0], b[1536]};
  }
}
