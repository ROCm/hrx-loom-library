// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include "motif/tensor/matrix_wmma.h"

namespace linear::bf16 {
namespace matrix = tensor::matrix::wave32;
namespace kernel = loom::kernel;
using Size = __SIZE_TYPE__;
using Index = loom::type::index;
using Operand = matrix::BFloat16x16;
using Output = loom::type::buffer<unsigned char>;

namespace detail {
[[loom::symbol("projection_bf16_project_panels")]]
void row_panels(Index rows, Index width, Index columns, Index panel, bool capped, float cap, const Operand* input, const Operand* weights, Output output);

[[loom::symbol("projection_store_sum")]]
void store_sum(bool capped, float cap, Index rows, Index columns, Index row, Index column, float sum, Output output);

template <unsigned Width>
LOOM_INLINE static const Operand* input_row(const Operand* input, unsigned row, unsigned rows) {
  // Padding lanes reuse a live row and still participate in every barrier.
  return input + Size(row < rows ? row : rows - 1) * (Width / 16);
}

template <unsigned Columns>
LOOM_INLINE static void publish(matrix::Accumulator sum, const matrix::Accumulator* partials, unsigned first, unsigned column, unsigned rows, unsigned lane, bool capped, float cap, Output output) {
  sum += partials[32 + lane];
  sum += partials[64 + lane];
  sum += partials[96 + lane];
  [[loom::unroll, loom::schedule("linear")]] for (unsigned element = 0; element < 8; ++element) {
    Index row = loom::index::cast(matrix::row(first, lane / 16, element));
    Index extent = loom::index::cast(rows);
    if (row < extent) store_sum(capped, cap, extent, Index(Columns), row, Index(column), sum[element], output);
  }
}

// Four waves share K. Within each wave, a weight fragment feeds every
// active 16-row bank before advancing to the next K fragment.
template <unsigned Width, unsigned Columns, unsigned Banks>
LOOM_INLINE static void tiles(unsigned rows, const Operand* input, const Operand* weights, bool capped, float cap, Output output) {
  static_assert(Banks == 1 || Banks == 2 || Banks == 4);
  constexpr unsigned packets = Width / 16;
  constexpr unsigned column_tiles = 1 + (Columns - 1) / 16;
  unsigned lane = kernel::subgroup::lane_id(), wave = kernel::subgroup::id();
  unsigned group = kernel::workgroup::id.x, groups = kernel::workgroup::count.x;
  auto partials = loom::buffer::alloca<matrix::Accumulator, loom::memory_space::workgroup, 32>(Banks * 128);
  Size tasks = Size((rows - 1) / (16 * Banks) + 1) * column_tiles;
  for (Size task = group; task < tasks; task += groups) {
    unsigned first = (task / column_tiles) * (16 * Banks);
    unsigned column = (task % column_tiles) * 16 + lane % 16;
    const auto* weight = weights + Size(column < Columns ? column : Columns - 1) * packets;
    const auto* a = input_row<Width>(input, first + lane % 16, rows);
    const auto* b = input_row<Width>(input, first + 16 + lane % 16, rows);
    const auto* c = input_row<Width>(input, first + 32 + lane % 16, rows);
    const auto* d = input_row<Width>(input, first + 48 + lane % 16, rows);
    matrix::Accumulator sum0{}, sum1{}, sum2{}, sum3{};
    for (unsigned base = 0; base + 16 <= packets; base += 16) {
      [[loom::unroll, loom::schedule("linear")]] for (unsigned i = 0; i < 4; ++i) {
        unsigned k = base + wave * 4 + i;
        auto w = matrix::load_operand(weight + k);
        sum0 = matrix::multiply(matrix::load_operand(a + k), w, sum0);
        if constexpr (Banks >= 2) sum1 = matrix::multiply(matrix::load_operand(b + k), w, sum1);
        if constexpr (Banks == 4) {
          sum2 = matrix::multiply(matrix::load_operand(c + k), w, sum2);
          sum3 = matrix::multiply(matrix::load_operand(d + k), w, sum3);
        }
      }
    }
    if constexpr (packets % 16) {
      for (unsigned k = packets / 16 * 16 + wave; k < packets; k += 4) {
        auto w = matrix::load_operand(weight + k);
        sum0 = matrix::multiply(matrix::load_operand(a + k), w, sum0);
        if constexpr (Banks >= 2) sum1 = matrix::multiply(matrix::load_operand(b + k), w, sum1);
        if constexpr (Banks == 4) {
          sum2 = matrix::multiply(matrix::load_operand(c + k), w, sum2);
          sum3 = matrix::multiply(matrix::load_operand(d + k), w, sum3);
        }
      }
    }
    unsigned slot = wave * 32 + lane;
    partials[slot] = sum0;
    if constexpr (Banks >= 2) partials[128 + slot] = sum1;
    if constexpr (Banks == 4) {
      partials[256 + slot] = sum2;
      partials[384 + slot] = sum3;
    }
    kernel::workgroup::barrier();
    if (wave == 0 && column < Columns) {
      publish<Columns>(sum0, partials, first, column, rows, lane, capped, cap, output);
      if constexpr (Banks >= 2) publish<Columns>(sum1, partials + 128, first + 16, column, rows, lane, capped, cap, output);
      if constexpr (Banks == 4) {
        publish<Columns>(sum2, partials + 256, first + 32, column, rows, lane, capped, cap, output);
        publish<Columns>(sum3, partials + 384, first + 48, column, rows, lane, capped, cap, output);
      }
    }
    kernel::workgroup::barrier();
  }
}
}  // namespace detail

// Project dense matrices with four subgroups per workgroup.
// The caller supplies the target's wave32 matrix capability and the output
// contract: cap > 0 writes soft-capped FP32, cap == 0 writes rounded BF16.
template <unsigned Width, unsigned Columns>
LOOM_INLINE static void project(unsigned rows, const Operand* input, const Operand* weights, Output output, bool wave32_matrix, float cap) {
  static_assert(Width > 0 && Width % 16 == 0 && Columns > 0);
  Index extent = loom::index::cast(rows);
  bool capped = cap > 0.0f;
  bool tiled = wave32_matrix && extent > Index(4);
  if (extent == Index(1)) {
    detail::row_panels(extent, Index(Width), Index(Columns), Index(1), capped, cap, input, weights, output);
  } else if (tiled) {
    if (rows <= 16) detail::tiles<Width, Columns, 1>(rows, input, weights, capped, cap, output);
    else if (rows <= 32) detail::tiles<Width, Columns, 2>(rows, input, weights, capped, cap, output);
    else detail::tiles<Width, Columns, 4>(rows, input, weights, capped, cap, output);
  } else {
    detail::row_panels(extent, Index(Width), Index(Columns), Index(4), capped, cap, input, weights, output);
  }
}
}  // namespace linear::bf16
