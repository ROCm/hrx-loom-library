// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/check.h>

struct Grid {
  // Width in merged patches.
  unsigned columns;
  // Height in merged patches.
  unsigned rows;
};

[[loom::symbol("muse.vision.grid")]] Grid grid(unsigned width, unsigned height, unsigned budget);

static bool selects(unsigned width, unsigned height, unsigned budget, unsigned columns, unsigned rows) {
  Grid actual = grid(width, height, budget);
  return actual.columns == columns && actual.rows == rows;
}

static bool selects_grids() {
  return selects(512, 512, 4096, 19, 19) &&
         selects(600, 400, 4096, 21, 14) &&
         selects(400, 600, 4096, 14, 21) &&
         selects(3200, 1800, 4096, 85, 48) &&
         selects(56, 28, 4096, 2, 1) &&
         selects(1, 1, 4096, 1, 1) &&
         selects(4096, 1, 4, 4, 1) &&
         selects(1, 4096, 4, 1, 4);
}

LOOM_CHECK_CASE(image_grid) {
  loom::check::expect_equal(selects_grids(), true);
}
