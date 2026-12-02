// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "motif/tensor/matrix_wmma.h"
#include <loomcxx/math.h>
#include <loomcxx/numeric.h>

namespace vision::attention {
namespace matrix = tensor::matrix::wave32;
using Half = std::float16_t;
using matrix::Accumulator;
using matrix::Float16x16;

namespace detail {
// One vector SSA value per 16 channels. Each fragment has a static identity
// throughout the key loop, including when the head is six fragments wide.
template <class Vector, unsigned Count> struct Fragments {
  // Channels of the current matrix panel.
  Vector value;
  // Remaining panels in increasing channel order.
  Fragments<Vector, Count - 1> tail;
};
template <class Vector> struct Fragments<Vector, 1> {
  // Channels of the last matrix panel.
  Vector value;
};

template <unsigned Count>
[[loom::inline]] static Fragments<Float16x16, Count> load_query(const Float16x16* input) {
  auto value = matrix::load_operand(input);
  if constexpr (Count == 1) return {value};
  else return {value, load_query<Count - 1>(input + 1)};
}

template <unsigned Count>
[[loom::inline]] static Accumulator dot(Fragments<Float16x16, Count> query, const Float16x16* keys, Accumulator sum) {
  sum = matrix::multiply(query.value, matrix::load_operand(keys), sum);
  if constexpr (Count == 1) return sum;
  else return dot(query.tail, keys + 1, sum);
}

template <unsigned Count>
[[loom::inline]] static Fragments<Accumulator, Count> update(Fragments<Accumulator, Count> previous, const Float16x16* input, Float16x16 weights, Float16x16 remainder, Accumulator scale) {
  auto value = matrix::load_operand(input);
  auto sum = matrix::multiply(remainder, value, matrix::multiply(weights, value, previous.value * scale));
  if constexpr (Count == 1) return {sum};
  else return {sum, update(previous.tail, input + 16, weights, remainder, scale)};
}

template <unsigned Count>
[[loom::inline]] static void publish(Fragments<Accumulator, Count> sums, float* output, unsigned element, float mass) {
  output[0] = sums.value[element] / mass;
  if constexpr (Count > 1) publish(sums.tail, output + 16, element, mass);
}
}  // namespace detail

// Four waves handle four query tiles in each workgroup. Y spans the heads;
// X strides over query tiles once the device has four groups per compute unit.
[[loom::inline]] static loom::kernel::configuration grid(unsigned rows, unsigned heads, unsigned units) {
  unsigned groups = (rows + 63) / 64, limit = (4 * units + heads - 1) / heads;
  return {{groups < limit ? groups : limit, heads, 1}, {128, 1, 1}};
}

// Each wave computes sixteen queries in one head. Q/K are [tile, row, channel]
// and V is [tile, channel, row]. The three head-major planes share one buffer.
// The first key is a tile boundary. The exclusive last key can end in a tile.
// The caller owns the partition into query tiles and the choice of key range.
template <unsigned Panels>
[[loom::inline]] static void attend_tile(const Half* head, unsigned plane_elements, unsigned tile, unsigned first_key, unsigned last_key, unsigned rows, unsigned row_stride, float score_scale, float* output) {
  constexpr unsigned width = 16 * Panels, tile_elements = 16 * width;
  unsigned lane = loom::kernel::subgroup::lane_id(), column = lane % 16;
  const auto* query = reinterpret_cast<const Float16x16*>(head + tile * tile_elements + column * width);
  auto queries = detail::load_query<Panels>(query);
  detail::Fragments<Accumulator, Panels> sums{};
  Accumulator peak{}, mass{};
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) peak[i] = -1.e30f;
  for (unsigned page = first_key / 16; page < (last_key + 15) / 16; ++page) {
    const auto* keys = reinterpret_cast<const Float16x16*>(head + plane_elements + page * tile_elements + column * width);
    Accumulator scores = detail::dot(queries, keys, {});
    bool live = page * 16 + column < last_key;
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) scores[i] = live ? scores[i] * score_scale : -1.e30f;
    Accumulator next = loom::kernel::subgroup::reduce::maxnumf<16>(loom::vector::maxnumf(peak, scores));
    Accumulator scale{}, probability{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
      scale[i] = loom::scalar::approximate::expf(peak[i] - next[i]);
      probability[i] = live ? loom::scalar::approximate::expf(scores[i] - next[i]) : 0.0f;
    }
    peak = next;
    mass = mass * scale + probability;
    // Two rounded BF16 terms retain the probability tail for the F16 value
    // product. Both terms use the same value fragment and F32 accumulator.
    auto rounded = loom::convert<matrix::BFloat16x8>(probability);
    auto weights = loom::convert<Float16x16>(matrix::repack_lhs(probability));
    auto remainder = loom::convert<Float16x16>(matrix::repack_lhs(matrix::bf16_remainder(probability, rounded)));
    const auto* values = reinterpret_cast<const Float16x16*>(head + 2 * plane_elements + page * tile_elements) + column;
    sums = detail::update(sums, values, weights, remainder, scale);
  }
  mass = loom::kernel::subgroup::reduce::addf<16>(mass);
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
    unsigned row = matrix::row(tile * 16, lane / 16, i);
    if (row < rows) {
      float* channels = output + row * row_stride + column;
      detail::publish(sums, channels, i, mass[i]);
    }
  }
}
}  // namespace vision::attention
