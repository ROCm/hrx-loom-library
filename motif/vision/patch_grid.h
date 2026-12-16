// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/index.h>

namespace vision::patch {
struct Position {
  // Spatial patch row in the padded image.
  loom::type::index row;
  // Spatial patch column in the padded image.
  loom::type::index column;
};

// Visit each 2x2 cell in reading order, starting from spatial patch zero.
[[loom::symbol("vision.patch.position_2x2")]] Position position_2x2(loom::type::index ordinal, loom::type::index cells_per_row);
}  // namespace vision::patch
