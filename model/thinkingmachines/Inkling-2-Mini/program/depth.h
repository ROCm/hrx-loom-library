// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>

namespace inkling::depth {

constexpr unsigned channels = 2304;
constexpr unsigned slots = 8;
// The decoder keeps saved block and recurrent endpoints in the other slots.
constexpr unsigned current_slot = slots - 1;
// The controller reads the inverse RMS at channel 2304. The trailer keeps
// the next row aligned for four-wide weight and activation loads.
constexpr unsigned mixture_stride = channels + 4;

constexpr unsigned threads = 128;
constexpr unsigned columns_per_thread = channels / threads;

static loom::kernel::configuration row_grid(unsigned rows, unsigned compute_units) {
  unsigned budget = 4 * compute_units;
  return {{rows < budget ? rows : budget, 1, 1}, {threads, 1, 1}};
}

LOOM_INLINE static float inverse_rms(float lane_squares) {
  float squares = loom::kernel::workgroup::reduce::addf(lane_squares);
  return loom::scalar::approximate::rsqrtf(squares / float(channels) + 1.e-6f);
}

}  // namespace inkling::depth
