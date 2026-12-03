// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <loomcxx/view.h>

namespace fish {

using Cohort = loom::type::view<loom::type::shape<4>, unsigned>;
using Configuration = loom::kernel::configuration;

// The host packs prompt rows contiguously. Acoustic and waveform kernels
// use the same first word for the number of live performances. Inline the
// grid arithmetic so command preparation can hoist it beside its cohort load.
[[loom::inline]] static inline unsigned bounded(unsigned groups, unsigned planes) {
  unsigned limit = 4096 / (planes ? planes : 1);
  return groups < limit ? groups : limit;
}

static inline Configuration rows_xy(Cohort cohort, unsigned columns, unsigned work_per_row) {
  return {{columns, cohort[0] * work_per_row, 1}, {64, 1, 1}};
}
static inline Configuration frames_xyz(Cohort cohort, unsigned columns, unsigned frames) {
  return {{columns, frames, cohort[0]}, {64, 1, 1}};
}
static inline Configuration filter_grid(Cohort cohort, unsigned columns, unsigned frames) {
  unsigned live = cohort[0];
  return {{columns, bounded(frames, columns * live), live}, {64, 1, 1}};
}
static inline Configuration linear_grid(Cohort cohort, unsigned, unsigned elements) {
  return {{bounded((cohort[0] * elements + 63) / 64, 1), 1, 1}, {64, 1, 1}};
}
static inline Configuration projection_grid(Cohort cohort, unsigned outputs, unsigned) {
  unsigned panels = (cohort[0] + 3) / 4;
  return {{bounded(outputs, panels), panels, 1}, {64, 1, 1}};
}
}  // namespace fish
