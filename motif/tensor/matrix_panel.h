// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/vector.h>

namespace tensor::matrix {
using HalfBits = unsigned short __attribute__((ext_vector_type(16)));
using Accumulator = float __attribute__((ext_vector_type(8)));

// Both operands hold sixteen half-width values in logical K order. The
// target layout supplies the number consumed by each native lane (8 or 16).
[[loom::symbol("tensor_matrix_panel_product")]] Accumulator panel_product(loom::type::index elements, bool bf16, HalfBits left, HalfBits right, Accumulator prior);
}  // namespace tensor::matrix
