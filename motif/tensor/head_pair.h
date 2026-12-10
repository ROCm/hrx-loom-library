// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/template.h>

namespace normalization {
// All lanes in the workgroup jointly cover one head, two channels per lane.
LOOM_TEMPLATE_DECL("normalization.rms_inverse_pair_f32") float rms_inverse_pair(float left, float right, float inverse_width, float epsilon);
}  // namespace normalization

namespace attention {
using Pair = float __attribute__((ext_vector_type(2)));
LOOM_TEMPLATE_DECL("attention.rotary_pair_f32") Pair rotate_pair(float left, float right, float cosine, float sine);
}  // namespace attention
