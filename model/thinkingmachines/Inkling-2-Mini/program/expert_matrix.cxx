// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert_paired_matrix.h"
#include "motif/format/ggml/nvfp4_bf16.h"

namespace kernel = loom::kernel;
namespace matrix = tensor::matrix::wave32;
namespace paired = inkling::expert::paired;
using BFloat = std::bfloat16_t;
using Operand = matrix::BFloat16x16;
using Index = loom::type::index;
using Offset = loom::type::offset;
using Weights = ggml::nvfp4::Buffer;
using ggml::nvfp4::Packet;

namespace {
using inkling::expert::choices;
using inkling::expert::hidden;
using inkling::expert::intermediate;
using inkling::expert::ActivationOrigin;
using inkling::expert::Products;
using inkling::expert::input_row;
using inkling::expert::minimum;
using inkling::expert::panel;
using inkling::expert::publish;
using inkling::expert::stride;

LOOM_INLINE Products scaled(Products products, float scale) { return {products.first * scale, products.second * scale}; }

template <bool Gate>
LOOM_INLINE void project(const unsigned* epoch, const unsigned* plan, const BFloat* acts, Weights weights, const float* scales, BFloat* result, BFloat* activations, BFloat* weight_rows) {
  constexpr unsigned k = Gate ? hidden : intermediate;
  constexpr unsigned n = Gate ? intermediate : hidden;
  constexpr unsigned blocks = k / panel;
  constexpr unsigned row_bytes = blocks * 36;
  unsigned expert = kernel::workgroup::id.y;
  unsigned group = kernel::workgroup::id.x;
  unsigned thread = kernel::workitem::id.x;
  unsigned wave = kernel::subgroup::id();
  unsigned producer = thread / 4, part = thread % 4;
  unsigned wave_row = wave / 4 * 32, wave_column = wave % 4 * 16;
  unsigned first_column = group * (Gate ? panel : 2 * panel);
  unsigned column = first_column + wave_column + unsigned(kernel::subgroup::lane_id()) % 16;
  auto routes = inkling::expert::assignments(epoch, plan, expert);
  auto input = loom::buffer::view<loom::type::dynamic, k>(acts, {Gate ? routes.rows : choices * routes.rows});
  auto output = loom::buffer::view<loom::type::dynamic, n>(result, {choices * routes.rows});
  unsigned weight_row = expert * hidden + first_column + producer;
  Offset primary{weight_row * row_bytes}, secondary{(weight_row + (Gate ? intermediate : panel)) * row_bytes};
  auto codebook = ggml_nvfp4_bf16_codebook();
  float scale = scales[expert];

  BFloat* other = weight_rows + panel * stride;
  auto input_tile = loom::buffer::view<panel, stride>(activations, {});
  auto weight_tile = loom::buffer::view<panel, stride>(weight_rows, {});
  auto second_tile = loom::buffer::view<panel, stride>(other, {});
  auto transpose = loom::encoding::layout::strided(1u, stride);
  auto right = loom::buffer::view<panel, panel>(weight_rows, {}, transpose);
  auto second_right = loom::buffer::view<panel, panel>(other, {}, transpose);
  for (unsigned chunk = 0; chunk < routes.count; chunk += panel) {
    Index token = input_row<Gate>(routes, chunk + producer, input);
    Operand current = loom::vector::load<Operand>(input, ActivationOrigin{token, Index{16 * part}});
    Packet first = ggml_nvfp4_load_chunk16(weights, primary, Index{part});
    Packet second = ggml_nvfp4_load_chunk16(weights, secondary, Index{part});
    paired::Accumulators sums{};
    unsigned base = chunk + wave_row;
    for (unsigned block = 0; block < blocks; ++block) {
      unsigned next_packet = minimum(block + 1, blocks - 1) * 4 + part;
      Operand next = loom::vector::load<Operand>(input, ActivationOrigin{token, Index{16 * next_packet}});
      Packet next_first = ggml_nvfp4_load_chunk16(weights, primary, Index{next_packet});
      Packet next_second = ggml_nvfp4_load_chunk16(weights, secondary, Index{next_packet});
      loom::vector::store(current, input_tile, {producer, 16 * part});
      loom::vector::store(ggml_nvfp4_scaled_bf16(codebook, first.scale, first.codes), weight_tile, {producer, 16 * part});
      loom::vector::store(ggml_nvfp4_scaled_bf16(codebook, second.scale, second.codes), second_tile, {producer, 16 * part});
      sums = paired::contract(input_tile, right, second_right, wave_row, wave_column, base, routes.count, sums);
      current = next;
      first = next_first;
      second = next_second;
    }
    publish<Gate, true>(output, routes, base, column, scaled(sums.first, scale));
    publish<Gate, true>(output, routes, base + 16, column, scaled(sums.second, scale));
  }
}

}  // namespace

[[loom::kernel(paired::gate_grid)]] void inkling_routed_gate_matrix(const unsigned* epoch, const unsigned* plan, const BFloat* acts, Weights weights, const float* scales, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride];
  LOOM_WORKGROUP alignas(64) BFloat weight_rows[2 * panel * stride];
  project<true>(epoch, plan, acts, weights, scales, out, activations, weight_rows);
}

[[loom::kernel(paired::down_grid)]] void inkling_routed_down_matrix(const unsigned* epoch, const unsigned* plan, const BFloat* acts, Weights weights, const float* scales, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride];
  LOOM_WORKGROUP alignas(64) BFloat weight_rows[2 * panel * stride];
  project<false>(epoch, plan, acts, weights, scales, out, activations, weight_rows);
}
