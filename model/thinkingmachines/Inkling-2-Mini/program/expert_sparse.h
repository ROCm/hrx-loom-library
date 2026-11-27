// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "expert.h"

#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/target.h>
#include <loomcxx/view.h>
#include <loomcxx/vector.h>
#include <stdfloat>

namespace inkling::expert::sparse {
namespace kernel = loom::kernel;
using Index = loom::type::index;
using Words = loom::type::buffer<const unsigned>;
using BFloat = std::bfloat16_t;
using Values = BFloat __attribute__((ext_vector_type(16)));
using Slots = unsigned __attribute__((ext_vector_type(8)));

struct Panel {
  // Weight bank shared by these assignments.
  Index expert;
  // Occupied prefix of the eight assignment slots.
  Index count;
  // Each assignment packs the original token row and its router choice.
  Slots slots;
};

struct Weight {
  // Sixteen decoded coefficients for one lane of the reduction.
  Values coefficients;
  // FP32 multiplier applied after the packet dot product.
  float scale;
};
}  // namespace inkling::expert::sparse

float linear_bf16_dot16(inkling::expert::sparse::Values left, inkling::expert::sparse::Values right);
loom::type::index inkling_expert_panel_count(loom::type::index rows, inkling::expert::sparse::Words plan);
inkling::expert::sparse::Panel inkling_load_expert_panel(loom::type::index rows, loom::type::index ordinal, inkling::expert::sparse::Words routes, inkling::expert::sparse::Words plan);

namespace inkling::expert::sparse {
constexpr unsigned waves = 4;

static kernel::configuration grid(Index rows, bool matrix, unsigned compute_units) {
  constexpr unsigned groups_per_unit = 8;
  constexpr unsigned max_units = hidden / groups_per_unit;
  unsigned groups = (compute_units < max_units ? compute_units : max_units) * groups_per_unit;
  return {{rows == Index{0} || matrix ? 0u : groups, 1, 1}, {waves * loom::target::subgroup::size(), 1, 1}};
}

// The router only publishes assignments from the current input packet.
LOOM_INLINE static Index routed_row(unsigned slot, auto view) {
  Index row{slot};
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::ge(row, 0));
  loom::assume(loom::predicate::lt(row, bound));
  return row;
}

struct Position {
  // Token or routed row in the activation matrix.
  Index row;
  // First input channel of the sixteen-value packet.
  Index channel;
};

struct BFloatRows {
  template <unsigned Width>
  LOOM_INLINE static auto bind(const BFloat* input, Index rows) {
    return loom::buffer::view<loom::type::dynamic, Width>(input, {rows});
  }
  template <unsigned Width>
  LOOM_INLINE static Values packet(auto input, unsigned row, unsigned packet) {
    return loom::vector::load<Values>(input, Position{routed_row(row, input), Index{16 * packet}});
  }
  template <unsigned Width>
  LOOM_INLINE static float scale(float weight_scale, auto, unsigned) { return weight_scale; }
};

LOOM_INLINE static float dot(Weight w, Values x) { return linear_bf16_dot16(w.coefficients, x) * w.scale; }

template <bool Gate, class Format>
LOOM_INLINE static BFloat finish(float primary, float gate_up, float scale, const float* gains, unsigned slot) {
  BFloat value = BFloat(primary * scale);
  if constexpr (Gate) return Format::gate(value, BFloat(gate_up * scale), gains, slot);
  return value;
}

// Per packet, each lane reads a column's weights once and reuses them
// across all live rows. Format supplies byte strides and gate/up ordering;
// its reader returns BF16 coefficients and an independent dot multiplier.
// Paired columns also reuse a single activation packet across both outputs.
template <bool Gate, class Format, unsigned Rows>
LOOM_INLINE static void columns(const Panel& panel, unsigned column, auto input, auto weights, auto scales, const float* gains, auto output) {
  using Input = typename Format::Input;
  constexpr unsigned width = Gate ? hidden : intermediate;
  constexpr unsigned outputs = Gate ? intermediate : hidden;
  constexpr unsigned row_bytes = Format::row_bytes(width);
  constexpr bool paired = Format::columns == 2;
  unsigned expert = loom::index::cast<unsigned>(panel.expert), count = loom::index::cast<unsigned>(panel.count);
  unsigned lane = kernel::subgroup::lane_id();
  unsigned first = (expert * (Gate ? 2 * outputs : outputs) + (Gate && Format::interleaved ? 2 * column : column)) * row_bytes;
  unsigned up = first + (Format::interleaved ? 1 : outputs) * row_bytes;
  using Bank = float __attribute__((ext_vector_type(Rows)));
  Bank primary{}, gate_up{}, next_primary{}, next_up{};
  for (unsigned packet = lane; packet < width / 16; packet += unsigned(kernel::subgroup::size())) {
    Weight first_weight = Format::weight(weights, scales, first, packet), up_weight{}, next_weight{}, next_up_weight{};
    if constexpr (Gate) up_weight = Format::weight(weights, scales, up, packet);
    if constexpr (paired) next_weight = Format::weight(weights, scales, first + row_bytes, packet);
    if constexpr (Gate && paired) next_up_weight = Format::weight(weights, scales, up + row_bytes, packet);
    [[loom::unroll, loom::schedule("linear")]] for (unsigned r = 0; r < Rows; ++r) {
      if (Rows < 8 || r < count) {
        unsigned slot = panel.slots[r];
        Values x = Input::template packet<width>(input, Gate ? slot / choices : slot, packet);
        primary[r] += dot(first_weight, x);
        if constexpr (Gate) gate_up[r] += dot(up_weight, x);
        if constexpr (paired) next_primary[r] += dot(next_weight, x);
        if constexpr (Gate && paired) next_up[r] += dot(next_up_weight, x);
      }
    }
  }
  [[loom::unroll, loom::schedule("linear")]] for (unsigned r = 0; r < Rows; ++r) {
    primary[r] = kernel::subgroup::reduce::addf(primary[r]);
    if constexpr (Gate) gate_up[r] = kernel::subgroup::reduce::addf(gate_up[r]);
    if constexpr (paired) next_primary[r] = kernel::subgroup::reduce::addf(next_primary[r]);
    if constexpr (Gate && paired) next_up[r] = kernel::subgroup::reduce::addf(next_up[r]);
  }
  if (lane == 0) {
    float outer = Format::expert_scale(scales, expert);
    [[loom::unroll, loom::schedule("linear")]] for (unsigned r = 0; r < Rows; ++r) {
      if (Rows < 8 || r < count) {
        unsigned slot = panel.slots[r];
        Index row = routed_row(slot, output);
        float scale = Input::template scale<width>(outer, input, Gate ? slot / choices : slot);
        output[row, Index{column}] = finish<Gate, Format>(primary[r], gate_up[r], scale, gains, slot);
        if constexpr (paired) output[row, Index{column + 1}] = finish<Gate, Format>(next_primary[r], next_up[r], scale, gains, slot);
      }
    }
  }
}

template <bool Gate, class Format>
LOOM_INLINE static void project(const unsigned* epoch, Words routes, Words plan, auto activations, auto weights, auto scales, const float* gains, BFloat* result) {
  using Input = typename Format::Input;
  constexpr unsigned width = Gate ? hidden : intermediate;
  constexpr unsigned outputs = Gate ? intermediate : hidden;
  constexpr unsigned panels = outputs / Format::columns;
  Index rows{epoch[0]};
  Index assignments = rows * Index{choices};
  auto input = Input::template bind<width>(activations, Gate ? rows : assignments);
  auto output = loom::buffer::view<loom::type::dynamic, outputs>(result, {assignments});
  unsigned count = loom::index::cast<unsigned>(inkling_expert_panel_count(rows, plan));
  unsigned first = unsigned(kernel::workgroup::id.x) * waves + unsigned(kernel::subgroup::id());
  unsigned stride = unsigned(kernel::workgroup::count.x) * waves;
  // The panel ordinal and output column each fit in a device index even
  // when their product would overflow it.
  unsigned tile = first % panels;
  unsigned advance = stride / panels, advance_tile = stride % panels;
  for (unsigned ordinal = first / panels; ordinal < count;) {
    auto panel = inkling_load_expert_panel(rows, Index{ordinal}, routes, plan);
    loom::assume(tile < panels);
    unsigned column = tile * Format::columns;
    if (panel.count == Index{1}) {
      columns<Gate, Format, 1>(panel, column, input, weights, scales, gains, output);
    } else if (Format::columns == 2 && panel.count == Index{2}) {
      columns<Gate, Format, 2>(panel, column, input, weights, scales, gains, output);
    } else {
      columns<Gate, Format, 8>(panel, column, input, weights, scales, gains, output);
    }
    tile += advance_tile;
    bool carry = tile >= panels;
    if (carry) tile -= panels;
    ordinal += advance + unsigned(carry);
  }
}
}  // namespace inkling::expert::sparse
