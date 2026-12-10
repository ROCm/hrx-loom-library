// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/format/block_scaled/packet.h"
#include <loomcxx/check.h>

static unsigned bits(unsigned char code) { return __builtin_bit_cast(unsigned, block_scaled::e8m0_scale(code)); }

static bool scale_is_nan(unsigned char code) {
  const float scale = block_scaled::e8m0_scale(code);
  return scale != scale;
}

LOOM_CHECK_CASE(e8m0_scales) {
  const unsigned minimum = bits(0);
  const unsigned first_normal = bits(1);
  const unsigned half = bits(126);
  const unsigned unit = bits(127);
  const unsigned maximum = bits(254);
  const bool reserved_is_nan = scale_is_nan(255);
  loom::check::expect_equal(minimum, 0x00400000u);
  loom::check::expect_equal(first_normal, 0x00800000u);
  loom::check::expect_equal(half, 0x3f000000u);
  loom::check::expect_equal(unit, 0x3f800000u);
  loom::check::expect_equal(maximum, 0x7f000000u);
  loom::check::expect_equal(reserved_is_nan, true);
}
