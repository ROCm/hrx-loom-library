// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/check.h>
#include <loomcxx/view.h>

struct Plan {
  // Packed starts, offsets, and signed coefficients.
  loom::type::buffer<int> table;
  // End of the final destination pixel's tap range.
  unsigned taps;
};

[[loom::symbol("text.image.lanczos_axis")]] Plan plan(unsigned source, unsigned target);

static int word(Plan axis, unsigned n) {
  return loom::buffer::view<1>(axis.table, loom::type::offset(4 * n), {})[0];
}

// Pillow's RGB8 Lanczos output for an impulse-rich row, resized in both
// directions. The clipped negative lobes at the ends are observable.
template <unsigned N> static bool resized(const int (&expected)[N]) {
  static constexpr int input[] = {0, 255, 0, 170, 7, 31, 240, 0, 127};
  const Plan axis = plan(9, N);
  for (unsigned x = 0; x < N; ++x) {
    int first = word(axis, x), begin = word(axis, N + x), end = word(axis, N + x + 1);
    int value = 1 << 21;
    for (int tap = begin; tap < end; ++tap) value += input[first + tap - begin] * word(axis, 2 * N + 1 + tap);
    int byte = value >> 22;
    if ((byte < 0 ? 0 : byte > 255 ? 255 : byte) != expected[x]) return false;
  }
  return unsigned(word(axis, 2 * N)) == axis.taps;
}

static constexpr int down[] = {107, 117, 42, 122, 82};
static constexpr int up[] = {0, 157, 228, 8, 101, 153, 7, 0, 138, 234, 42, 34, 144};

static bool resized_both() { return resized(down) && resized(up); }

LOOM_CHECK_CASE(resize_lanczos) {
  loom::check::expect_equal(resized_both(), true);
}
