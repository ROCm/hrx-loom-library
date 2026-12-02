// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/text/epoch.h"

namespace inkling {

using text::epoch::Epoch;
using text::epoch::Span;

// Every live token has one coordinate, including prompt rows without a score.
struct Coordinate {
  // Resident session whose attention and convolution state this token uses.
  unsigned resident;
  // Absolute token position in that session.
  unsigned position;
  // Offset of the span's first token within the packed epoch.
  unsigned first_token;
  // Exclusive absolute position following the span.
  unsigned end;

  LOOM_INLINE unsigned start_position(unsigned row) const { return position - (row - first_token); }
};

static_assert(sizeof(Coordinate) == 4 * sizeof(unsigned));

}  // namespace inkling
