// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace inkling::vision {

// A decoder image token covers 2 x 2 patches of 20 x 20 display pixels.
constexpr unsigned merged_side = 40;
constexpr unsigned maximum_rows = 256;

constexpr unsigned merged_axis(unsigned pixels) {
  return (pixels + merged_side - 1) / merged_side;
}

// The native inspector has bounded each display extent to maximum_rows
// cells. A zero result means the padded grid exceeds the projector workspace.
[[loom::symbol("inkling.vision.admitted_rows")]] unsigned admitted_rows(unsigned width, unsigned height);

}  // namespace inkling::vision
