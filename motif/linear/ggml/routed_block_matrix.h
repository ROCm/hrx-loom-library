// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/view.h>
#include <stdfloat>

namespace ggml::routed {
using Index = loom::type::index;
using Input = loom::type::buffer<const std::bfloat16_t>;
using Output = loom::type::buffer<std::bfloat16_t>;
using Weights = loom::type::buffer<const unsigned char>;
using Scratch = loom::type::buffer<unsigned char>;
using Members = loom::type::view<loom::type::shape<loom::type::dynamic>, const unsigned>;

// Byte extent of the 16-byte-aligned workgroup arena reused across panels.
[[loom::symbol("ggml_routed_down_workspace")]] loom::type::offset workspace(bool q8);

// A 256-thread group projects one 128-column tile for 1 to 128 live rows.
// Each live member selects both an activation and its destination. The view
// contains at least that many IDs. K is divisible by 64 and N by 128.
[[loom::symbol("ggml_routed_down_q8_bf16")]] void down_q8_bf16(Index routes, Index inputs, Index outputs, Index expert, Index column, Index live, Members members, Input activations, Weights weights, Output output, Scratch scratch);
}  // namespace ggml::routed
