// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/tensor/matrix_wmma.h"

#include <loomcxx/numeric.h>
#include <loomcxx/target.h>

namespace kernel = loom::kernel;
namespace matrix = tensor::matrix::wave32;
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float16 = float __attribute__((ext_vector_type(16)));
using Words = unsigned __attribute__((ext_vector_type(16)));

constexpr unsigned channels = 2304;
constexpr unsigned experts = 128;
constexpr unsigned matrix_threshold = 64;
constexpr unsigned waves = 4;

LOOM_TEMPLATE_DECL("inkling.matrix.wmma16") bool has_wave_matrix();

static kernel::configuration router_grid(unsigned rows, unsigned compute_units) {
  unsigned rows_per_group = rows >= matrix_threshold ? 32 * waves : 4;
  unsigned columns_per_group = rows >= matrix_threshold ? 16 : waves;
  unsigned tiles = rows / rows_per_group + (rows % rows_per_group != 0);
  return {{experts / columns_per_group, tiles < compute_units ? tiles : compute_units, 1}, {waves * loom::target::subgroup::size(), 1, 1}};
}

template <class Weight>
LOOM_INLINE static void project_matrix(unsigned rows, const matrix::BFloat16x16* activations, const Weight* weights, float* logits) {
  constexpr unsigned packets = channels / 16;
  unsigned lane = kernel::subgroup::lane_id(), column = lane % 16;
  unsigned expert = unsigned(kernel::workgroup::id.x) * 16 + column;
  unsigned tile = unsigned(kernel::workgroup::id.y) * waves + unsigned(kernel::subgroup::id());
  for (unsigned first = tile * 32; first < rows; first += unsigned(kernel::workgroup::count.y) * (32 * waves)) {
    unsigned row0 = first + column, row1 = row0 + 16;
    const auto* x0 = activations + (row0 < rows ? row0 : rows - 1) * packets;
    const auto* x1 = activations + (row1 < rows ? row1 : rows - 1) * packets;
    matrix::Accumulator sum0{}, sum1{};
    for (unsigned packet = 0; packet < packets; ++packet) {
      auto weight = weights[expert * packets + packet];
      // A routing decision can depend on low bits of the FP32 coefficients.
      // Feed their leading BF16 part and both residuals through the same tile.
      auto high = loom::convert<matrix::BFloat16x16>(weight);
      auto a = x0[packet], b = x1[packet];
      // Add K16 partials in FP32 so rounding in a native matrix accumulator
      // is confined to a single dot product.
      auto dot0 = matrix::multiply(a, high, {});
      auto dot1 = matrix::multiply(b, high, {});
      if constexpr (__is_same(Weight, Float16)) {
        // Both row tiles share this weight. Skip the residual products when
        // every FP32 coefficient in the wave is already exactly BF16.
        unsigned bits = loom::vector::reduce::ori(__builtin_bit_cast(Words, weight), 0u);
        if (kernel::subgroup::vote::any((bits & 0xffffu) != 0)) {
          Float16 remainder = weight - loom::convert<Float16>(high);
          auto low = loom::convert<matrix::BFloat16x16>(remainder);
          auto tail = loom::convert<matrix::BFloat16x16>(remainder - loom::convert<Float16>(low));
          dot0 += matrix::multiply(a, low, {}) + matrix::multiply(a, tail, {});
          dot1 += matrix::multiply(b, low, {}) + matrix::multiply(b, tail, {});
        }
      }
      sum0 += dot0;
      sum1 += dot1;
    }
    [[loom::unroll]] for (unsigned element = 0; element < 8; ++element) {
      unsigned row = matrix::row(first, lane / 16, element);
      if (row < rows) logits[row * experts + expert] = sum0[element];
      if (row + 16 < rows) logits[(row + 16) * experts + expert] = sum1[element];
    }
  }
}

LOOM_INLINE static void store_score(Float4 sum, unsigned lane, float* output) {
  float dot = kernel::subgroup::reduce::addf(sum[0] + sum[1] + sum[2] + sum[3]);
  if (lane == 0) *output = dot;
}

template <class Weight>
LOOM_INLINE static void project_panel(unsigned rows, unsigned expert, const BFloat4* x, const Weight* weights, float* logits) {
  constexpr unsigned packets = channels / 4;
  unsigned lane = kernel::subgroup::lane_id(), width = kernel::subgroup::size();
  const auto* w = weights + expert * packets;
  for (unsigned first = 4 * unsigned(kernel::workgroup::id.y); first < rows; first += 4 * unsigned(kernel::workgroup::count.y)) {
    Float4 a{}, b{}, c{}, d{};
    for (unsigned packet = lane; packet < packets; packet += width) {
      auto weight = loom::convert<Float4>(w[packet]);
      a += weight * loom::convert<Float4>(x[first * packets + packet]);
      if (first + 1 < rows) b += weight * loom::convert<Float4>(x[(first + 1) * packets + packet]);
      if (first + 2 < rows) c += weight * loom::convert<Float4>(x[(first + 2) * packets + packet]);
      if (first + 3 < rows) d += weight * loom::convert<Float4>(x[(first + 3) * packets + packet]);
    }
    store_score(a, lane, logits + first * experts + expert);
    if (first + 1 < rows) store_score(b, lane, logits + (first + 1) * experts + expert);
    if (first + 2 < rows) store_score(c, lane, logits + (first + 2) * experts + expert);
    if (first + 3 < rows) store_score(d, lane, logits + (first + 3) * experts + expert);
  }
}

template <class PanelWeight, class MatrixWeight, class Weight>
LOOM_INLINE static void project(const unsigned* epoch, const std::bfloat16_t* activations, const Weight* weights, float* logits) {
  unsigned rows = epoch[0];
  unsigned first = unsigned(kernel::workgroup::id.x) * waves;
  unsigned wave = kernel::subgroup::id();
  auto x = reinterpret_cast<const BFloat4*>(activations);
  auto w = reinterpret_cast<const PanelWeight*>(weights);
  if (rows >= matrix_threshold) {
    if (has_wave_matrix()) {
      project_matrix(rows, reinterpret_cast<const matrix::BFloat16x16*>(activations), reinterpret_cast<const MatrixWeight*>(weights), logits);
    } else {
      // A large-packet group owns sixteen experts on every target. Each
      // subgroup covers four of them when the target uses scalar arithmetic.
      for (unsigned panel = 0; panel < 16 / waves; ++panel) {
        project_panel(rows, first * (16 / waves) + wave + panel * waves, x, w, logits);
      }
    }
    return;
  }
  project_panel(rows, first + wave, x, w, logits);
}

[[loom::kernel(router_grid)]] void inkling_router_project(const unsigned* epoch, const std::bfloat16_t* activations, const float* weights, float* logits) {
  project<Float4, Float16>(epoch, activations, weights, logits);
}

[[loom::kernel(router_grid)]] void inkling_bf16_router_project(const unsigned* epoch, const std::bfloat16_t* activations, const std::bfloat16_t* weights, float* logits) {
  project<BFloat4, matrix::BFloat16x16>(epoch, activations, weights, logits);
}
