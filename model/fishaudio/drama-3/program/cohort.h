// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>

namespace fish {

using Configuration = loom::kernel::configuration;

[[loom::inline]] static inline unsigned bounded(unsigned groups, unsigned planes) {
  unsigned limit = 4096 / (planes ? planes : 1);
  // Every nonempty plane needs a workgroup to start its grid-stride loop.
  if (!limit) limit = 1;
  return groups < limit ? groups : limit;
}

// Rows are sampled once at command entry and shared by every grid.
static inline Configuration rows_xy(unsigned rows, unsigned columns, unsigned work_per_row) {
  return {{columns, rows * work_per_row, 1}, {64, 1, 1}};
}
// A workgroup walks channel panels within one logical row. Routed operations
// contribute one logical row per selected expert.
static inline Configuration row_panels(unsigned rows, unsigned columns, unsigned entries_per_row) {
  unsigned entries = rows * entries_per_row;
  return {{bounded(columns, entries), entries, 1}, {64, 1, 1}};
}
static inline Configuration frames_xyz(unsigned rows, unsigned columns, unsigned frames) {
  return {{columns, frames, rows}, {64, 1, 1}};
}
static inline Configuration filter_grid(unsigned rows, unsigned columns, unsigned frames) {
  return {{columns, bounded(frames, columns * rows), rows}, {64, 1, 1}};
}
[[loom::inline]] static inline unsigned linear_groups(unsigned rows, unsigned elements) {
  return bounded((rows * elements + 63) / 64, 1);
}
static inline Configuration linear_grid(unsigned rows, unsigned, unsigned elements) {
  return {{linear_groups(rows, elements), 1, 1}, {64, 1, 1}};
}
}  // namespace fish
