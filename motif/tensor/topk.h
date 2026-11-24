// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/template.h>

namespace selection {

struct Winner {
  // Highest finite candidate score.
  float score;
  // Lowest nonnegative ID attaining that score.
  unsigned id;
};

// Every lane contributes one candidate and receives the same winner.
LOOM_TEMPLATE_DECL("selection.argmax_f32.workgroup") Winner workgroup_argmax(float score, unsigned id);

}  // namespace selection
