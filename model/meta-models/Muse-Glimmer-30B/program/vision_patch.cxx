// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/vision/position_grid.h"
#include <loomcxx/kernel.h>

namespace kernel = loom::kernel;

static kernel::configuration patch_grid(unsigned columns, unsigned rows, unsigned units) {
  unsigned patches = columns * rows;
  unsigned groups = 4 * units;
  return {{patches < groups ? patches : groups, 1, 1}, {128, 1, 1}};
}

// The checkpoint resizes its learned grid to [patch columns, patch rows] and
// flattens it onto the row-major patch sequence. Height is consequently the
// inner interpolation extent. A square image cannot distinguish these orders.
[[loom::kernel(patch_grid)]] void muse_vision_patch_position(const unsigned* grid, const float* positions, float* patches) {
  unsigned columns = grid[0], rows = grid[1];
  for (unsigned row = kernel::workgroup::id.x; row < columns * rows; row += unsigned(kernel::workgroup::count.x)) {
    auto x = vision::position::axis<vision::position::Padding::zeros>(row % rows, rows, 32);
    auto y = vision::position::axis<vision::position::Padding::zeros>(row / rows, columns, 32);
    for (unsigned channel = kernel::workitem::id.x; channel < 1536; channel += 128)
      patches[row * 1536 + channel] += vision::position::sample(positions + channel, 32, 1536, x, y);
  }
}
