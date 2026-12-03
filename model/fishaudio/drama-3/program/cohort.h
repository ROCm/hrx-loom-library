// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>

namespace fish {

using Configuration = loom::kernel::configuration;

[[loom::inline]] static inline unsigned bounded(unsigned groups, unsigned planes) {
  unsigned limit = 4096 / (planes ? planes : 1);
  return groups < limit ? groups : limit;
}

// Rows are sampled once at command entry and shared by every grid.
static inline Configuration rows_xy(unsigned rows, unsigned columns, unsigned work_per_row) {
  return {{columns, rows * work_per_row, 1}, {64, 1, 1}};
}
static inline Configuration frames_xyz(unsigned rows, unsigned columns, unsigned frames) {
  return {{columns, frames, rows}, {64, 1, 1}};
}
static inline Configuration filter_grid(unsigned rows, unsigned columns, unsigned frames) {
  return {{columns, bounded(frames, columns * rows), rows}, {64, 1, 1}};
}
static inline Configuration linear_grid(unsigned rows, unsigned, unsigned elements) {
  return {{bounded((rows * elements + 63) / 64, 1), 1, 1}, {64, 1, 1}};
}
static inline Configuration projection_grid(unsigned rows, unsigned outputs, unsigned) {
  unsigned panels = (rows + 3) / 4;
  return {{bounded(outputs, panels), panels, 1}, {64, 1, 1}};
}
}  // namespace fish
