// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

namespace {
struct Grid {
  // Merged patch columns, each covering 28 resized pixels.
  unsigned columns;
  // Merged patch rows, each covering 28 resized pixels.
  unsigned rows;
};
}  // namespace

// Choose among the four integer neighbors of the continuous grid. Aspect
// error is measured as height/width, as in the publisher's image processor.
// Equal errors favor the higher-resolution grid. A panoramic input with a
// one-cell short axis still fits the caller's token budget.
[[loom::symbol("muse.vision.grid")]] Grid image_grid(unsigned width, unsigned height, unsigned budget) {
  double rows = double(height) / 28.0, columns = double(width) / 28.0;
  if (rows * columns > double(budget)) {
    const double aspect = double(width) / double(height);
    rows = __builtin_sqrt(double(budget) / aspect);
    columns = rows * aspect;
  }
  const unsigned first_column = unsigned(columns), last_column = unsigned(__builtin_ceil(columns));
  const unsigned first_row = unsigned(rows), last_row = unsigned(__builtin_ceil(rows));
  Grid best{0, 0};
  unsigned best_error = 0;
  for (unsigned y = first_row; y <= last_row; ++y) {
    for (unsigned x = first_column; x <= last_column; ++x) {
      if (!x || !y || x * y > budget) continue;
      const unsigned left = y * width, right = x * height;
      const unsigned error = left > right ? left - right : right - left;
      // The common image width cancels in the two rational comparisons.
      const auto candidate = static_cast<unsigned long long>(error) * best.columns;
      const auto prior = static_cast<unsigned long long>(best_error) * x;
      if (!best.columns || candidate < prior || (candidate == prior && x * y > best.columns * best.rows)) {
        best = {x, y};
        best_error = error;
      }
    }
  }
  if (best.columns) return best;
  return width >= height ? Grid{budget, 1} : Grid{1, budget};
}
