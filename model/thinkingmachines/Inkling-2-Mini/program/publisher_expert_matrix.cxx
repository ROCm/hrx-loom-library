// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert_paired_matrix.h"
#include "publisher_expert.h"

namespace kernel = loom::kernel;
namespace expert = inkling::expert;
namespace matrix = tensor::matrix::wave32;
namespace paired = inkling::expert::paired;
namespace publisher = inkling::expert::publisher;
using BFloat = std::bfloat16_t;
using Operand = matrix::BFloat16x16;
using block_scaled::E4M3x16;
using block_scaled::Nibbles16;
using expert::choices;
using expert::hidden;
using expert::intermediate;
using expert::panel;
using expert::stride;

namespace {
template <bool Gate, unsigned Width, class Output, class Input>
LOOM_INLINE void publish(Output output, expert::Assignments routes, unsigned first, unsigned column,
                         expert::Products sums, Input input, const float* gains, float weight_scale) {
  unsigned step = matrix::row_stride();
  unsigned start = matrix::row(first, unsigned(kernel::subgroup::lane_id()) / 16, 0);
  unsigned end = expert::minimum(routes.count, start + 8 * step);
  for (unsigned i = start; i < end; i += step) {
    unsigned slot = routes.slots[i];
    loom::assume(slot < routes.rows * choices);
    unsigned element = (i - start) / step;
    float scale = weight_scale * publisher::input_scale<Width>(input, Gate ? slot / choices : slot);
    BFloat primary = BFloat(sums.first[element] * scale);
    BFloat secondary = BFloat(sums.second[element] * scale);
    if constexpr (Gate) {
      output[slot, column] = publisher::activated(primary, secondary, gains[slot]);
    } else {
      output[slot, column] = primary;
      output[slot, column + panel] = secondary;
    }
  }
}

template <bool Gate, class Input, class Weight>
LOOM_INLINE void project(const unsigned* epoch, const unsigned* plan, Input input, Weight weights, const unsigned char* scales,
                         float weight_scale, const float* gains, BFloat* result, BFloat* activations, BFloat* coefficients) {
  constexpr unsigned width = Gate ? hidden : intermediate, outputs = Gate ? intermediate : hidden;
  constexpr unsigned packets = width / 16, weight_rows = Gate ? 2 * outputs : outputs;
  unsigned bank = kernel::workgroup::id.y;
  unsigned first_column = kernel::workgroup::id.x * (Gate ? panel : 2 * panel);
  unsigned thread = kernel::workitem::id.x, producer = thread / 4, part = thread % 4;
  unsigned wave = kernel::subgroup::id(), wave_row = wave / 4 * 32, wave_column = wave % 4 * 16;
  unsigned column = first_column + wave_column + unsigned(kernel::subgroup::lane_id()) % 16;
  // In the publisher table a gate row is immediately followed by its up row.
  unsigned primary = (bank * weight_rows + (Gate ? 2 : 1) * (first_column + producer)) * packets;
  unsigned secondary = primary + (Gate ? 1 : panel) * packets;
  auto routes = expert::assignments(epoch, plan, bank);
  auto output = loom::buffer::view<loom::type::dynamic, outputs>(result, {choices * routes.rows});
  auto input_tile = loom::buffer::view<panel, stride>(activations, {});
  BFloat* other = coefficients + panel * stride;
  auto weight_tile = loom::buffer::view<panel, stride>(coefficients, {});
  auto second_tile = loom::buffer::view<panel, stride>(other, {});
  auto transpose = loom::encoding::layout::strided(1u, stride);
  auto right = loom::buffer::view<panel, panel>(coefficients, {}, transpose);
  auto second_right = loom::buffer::view<panel, panel>(other, {}, transpose);
  for (unsigned chunk = 0; chunk < routes.count; chunk += panel) {
    unsigned slot = routes.slots[expert::minimum(chunk + producer, routes.count - 1)];
    loom::assume(slot < choices * routes.rows);
    unsigned row = Gate ? slot / choices : slot;
    unsigned base = chunk + wave_row;
    paired::Accumulators sums{};
    for (unsigned block = 0; block < width / panel; ++block) {
      unsigned packet = 4 * block + part;
      loom::vector::store(publisher::input_packet<width>(input, row, packet), input_tile, {producer, 16 * part});
      loom::vector::store(publisher::weight_packet(weights, scales, primary + packet), weight_tile, {producer, 16 * part});
      loom::vector::store(publisher::weight_packet(weights, scales, secondary + packet), second_tile, {producer, 16 * part});
      sums = paired::contract(input_tile, right, second_right, wave_row, wave_column, base, routes.count, sums);
    }
    publish<Gate, width>(output, routes, base, column, sums.first, input, gains, weight_scale);
    publish<Gate, width>(output, routes, base + 16, column, sums.second, input, gains, weight_scale);
  }
}
}  // namespace

[[loom::kernel(paired::gate_grid)]] void inkling_publisher_nvfp4_gate_matrix(const unsigned* epoch, const unsigned* plan, const unsigned* input, const Nibbles16* weights, const unsigned char* scales, const float* amax, const float* denominator, const float* gains, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride], coefficients[2 * panel * stride];
  project<true>(epoch, plan, input, weights, scales, amax[unsigned(kernel::workgroup::id.y)] / denominator[0], gains, out, activations, coefficients);
}

[[loom::kernel(paired::down_grid)]] void inkling_publisher_nvfp4_down_matrix(const unsigned* epoch, const unsigned* plan, const unsigned* input, const Nibbles16* weights, const unsigned char* scales, const float* amax, const float* denominator, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride], coefficients[2 * panel * stride];
  project<false>(epoch, plan, input, weights, scales, amax[unsigned(kernel::workgroup::id.y)] / denominator[0], nullptr, out, activations, coefficients);
}

[[loom::kernel(paired::gate_grid)]] void inkling_publisher_mxfp8_gate_matrix(const unsigned* epoch, const unsigned* plan, const Operand* input, const E4M3x16* weights, const unsigned char* scales, const float* gains, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride], coefficients[2 * panel * stride];
  project<true>(epoch, plan, input, weights, scales, 1.0f, gains, out, activations, coefficients);
}

[[loom::kernel(paired::down_grid)]] void inkling_publisher_mxfp8_down_matrix(const unsigned* epoch, const unsigned* plan, const Operand* input, const E4M3x16* weights, const unsigned char* scales, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride], coefficients[2 * panel * stride];
  project<false>(epoch, plan, input, weights, scales, 1.0f, nullptr, out, activations, coefficients);
}
