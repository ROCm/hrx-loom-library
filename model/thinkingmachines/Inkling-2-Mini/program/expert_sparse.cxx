// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert.h"

#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/predicate.h>
#include <loomcxx/target.h>
#include <loomcxx/view.h>
#include <loomcxx/vector.h>
#include <stdfloat>

namespace kernel = loom::kernel;
using Index = loom::type::index;
using Offset = loom::type::offset;
using Words = loom::type::buffer<const unsigned>;
using Weights = loom::type::buffer<const unsigned char>;
using BFloat = std::bfloat16_t;
using Values = BFloat __attribute__((ext_vector_type(16)));
using SignedCodes = signed char __attribute__((ext_vector_type(16)));
using Slots = unsigned __attribute__((ext_vector_type(8)));
using Floats = float __attribute__((ext_vector_type(16)));

struct Position {
  // Token or routed row in the activation matrix.
  Index row;
  // First input channel of the sixteen-value packet.
  Index channel;
};

struct ExpertPanel {
  // Weight bank shared by these assignments.
  Index expert;
  // Occupied prefix of the eight assignment slots.
  Index count;
  // Each assignment packs the original token row and its router choice.
  Slots slots;
};

struct Codes {
  // Signed integer weights before applying the quantization scale.
  SignedCodes coefficients;
  // FP32 factor for the whole sixteen-value packet.
  float scale;
};

float ggml_bf16_code_dot16(Values coefficients, Values inputs);
Index inkling_expert_panel_count(Index rows, Words plan);
ExpertPanel inkling_load_expert_panel(Index rows, Index ordinal, Words routes, Words plan);
Codes ggml_nvfp4_load_codes16(Weights weights, Offset row_origin, Index packet);
Codes ggml_q8_0_load_chunk16(Weights weights, Offset scale_origin, Offset code_origin);

namespace {
using inkling::expert::choices;
using inkling::expert::hidden;
using inkling::expert::intermediate;
constexpr unsigned waves = 4;

enum class Projection { gate_up, down };
enum class Format { nvfp4, q8_0 };

kernel::configuration sparse_grid(Index rows, bool matrix, unsigned compute_units) {
  constexpr unsigned groups_per_unit = 8;
  constexpr unsigned max_units = hidden / groups_per_unit;
  unsigned groups = (compute_units < max_units ? compute_units : max_units) * groups_per_unit;
  return {{rows == Index{0} || matrix ? 0u : groups, 1, 1}, {waves * loom::target::subgroup::size(), 1, 1}};
}

template <bool Nvfp4>
LOOM_INLINE Codes read_codes(Weights weights, unsigned row_origin, unsigned packet) {
  if constexpr (Nvfp4) {
    return ggml_nvfp4_load_codes16(weights, Offset{row_origin}, Index{packet});
  } else {
    unsigned block = row_origin + (packet / 2) * 34;
    return ggml_q8_0_load_chunk16(weights, Offset{block}, Offset{block + 2 + (packet % 2) * 16});
  }
}

struct Weight {
  // The integer code fits in BF16 exactly.
  Values coefficients;
  // Factor applied after reducing the packet dot product.
  float scale;
};

template <bool Nvfp4>
LOOM_INLINE Weight weight(Weights weights, unsigned origin, unsigned packet) {
  Codes codes = read_codes<Nvfp4>(weights, origin, packet);
  return {loom::convert<Values>(loom::convert<Floats>(codes.coefficients)), codes.scale};
}

LOOM_INLINE float contribution(Weight w, Values x) {
  return ggml_bf16_code_dot16(w.coefficients, x) * w.scale;
}

LOOM_INLINE float expert_scale(const float* scales, unsigned expert) { return scales[expert]; }
LOOM_INLINE float expert_scale(float scale, unsigned) { return scale; }

// Panel construction only publishes assignments from the live input packet.
LOOM_INLINE Index routed_row(unsigned slot, auto view) {
  Index row{slot};
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::ge(row, 0));
  loom::assume(loom::predicate::lt(row, bound));
  return row;
}

template <bool Gate>
LOOM_INLINE BFloat finish(float primary, float gate_up, float scale) {
  BFloat value = BFloat(primary * scale);
  if constexpr (Gate) {
    BFloat up = BFloat(gate_up * scale);
    return BFloat(inkling::expert::clipped_swiglu(float(value), float(up)));
  }
  return value;
}

// Each weight packet is decoded once per subgroup lane. The output columns
// share an activation packet, and each vector accumulator carries every live
// token assigned to this expert without addressable scratch.
template <bool Gate, bool Nvfp4, unsigned Rows>
LOOM_INLINE void columns(const ExpertPanel& panel, unsigned column, auto input, Weights weights, auto scales, auto output) {
  constexpr unsigned width = Gate ? hidden : intermediate;
  constexpr unsigned outputs = Gate ? intermediate : hidden;
  constexpr unsigned row_bytes = Nvfp4 ? (width / 64) * 36 : (width / 32) * 34;
  unsigned expert = loom::index::cast<unsigned>(panel.expert), count = loom::index::cast<unsigned>(panel.count);
  unsigned lane = kernel::subgroup::lane_id();
  unsigned first = (expert * (Gate ? 2 * outputs : outputs) + column) * row_bytes;
  unsigned up = first + outputs * row_bytes;
  using Bank = float __attribute__((ext_vector_type(Rows)));
  Bank primary{}, gate_up{}, next_primary{}, next_up{};
  for (unsigned packet = lane; packet < width / 16; packet += unsigned(kernel::subgroup::size())) {
    Weight first_weight = weight<Nvfp4>(weights, first, packet), up_weight{}, next_weight{}, next_up_weight{};
    if constexpr (Gate) up_weight = weight<Nvfp4>(weights, up, packet);
    if constexpr (Nvfp4) next_weight = weight<Nvfp4>(weights, first + row_bytes, packet);
    if constexpr (Gate && Nvfp4) next_up_weight = weight<Nvfp4>(weights, up + row_bytes, packet);
    [[loom::unroll, loom::schedule("linear")]] for (unsigned r = 0; r < Rows; ++r) {
      if (Rows < 8 || r < count) {
        unsigned record = panel.slots[r];
        unsigned row = Gate ? record / choices : record;
        Values x = loom::vector::load<Values>(input, Position{routed_row(row, input), Index{16 * packet}});
        primary[r] += contribution(first_weight, x);
        if constexpr (Gate) gate_up[r] += contribution(up_weight, x);
        if constexpr (Nvfp4) next_primary[r] += contribution(next_weight, x);
        if constexpr (Gate && Nvfp4) next_up[r] += contribution(next_up_weight, x);
      }
    }
  }
  // Reduce each register component across lanes before lane zero scatters the
  // live rows. Scalar components also fit native shader subgroup arithmetic.
  [[loom::unroll, loom::schedule("linear")]] for (unsigned r = 0; r < Rows; ++r) {
    primary[r] = kernel::subgroup::reduce::addf(primary[r]);
    if constexpr (Gate) gate_up[r] = kernel::subgroup::reduce::addf(gate_up[r]);
    if constexpr (Nvfp4) next_primary[r] = kernel::subgroup::reduce::addf(next_primary[r]);
    if constexpr (Gate && Nvfp4) next_up[r] = kernel::subgroup::reduce::addf(next_up[r]);
  }
  if (lane == 0) {
    float scale = expert_scale(scales, expert);
    [[loom::unroll, loom::schedule("linear")]] for (unsigned r = 0; r < Rows; ++r) {
      if (Rows < 8 || r < count) {
        Index row = routed_row(panel.slots[r], output);
        output[row, Index{column}] = finish<Gate>(primary[r], gate_up[r], scale);
        if constexpr (Nvfp4) output[row, Index{column + 1}] = finish<Gate>(next_primary[r], next_up[r], scale);
      }
    }
  }
}

template <Projection projection, Format format>
LOOM_INLINE void project(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, auto scales, BFloat* result) {
  constexpr bool gated = projection == Projection::gate_up;
  constexpr bool nvfp4 = format == Format::nvfp4;
  constexpr unsigned span = nvfp4 ? 2 : 1;
  constexpr unsigned panels = (gated ? intermediate : hidden) / span;
  Index rows{epoch[0]};
  constexpr unsigned width = gated ? hidden : intermediate;
  constexpr unsigned outputs = gated ? intermediate : hidden;
  Index assignments = rows * Index{choices};
  auto input = loom::buffer::view<loom::type::dynamic, width>(activations, {gated ? rows : assignments});
  auto output = loom::buffer::view<loom::type::dynamic, outputs>(result, {assignments});
  unsigned count = loom::index::cast<unsigned>(inkling_expert_panel_count(rows, plan));
  unsigned first = unsigned(kernel::workgroup::id.x) * waves + unsigned(kernel::subgroup::id());
  unsigned stride = unsigned(kernel::workgroup::count.x) * waves;
  // Keep the panel ordinal and column separate as the resident waves advance.
  // Their product may exceed the width of a device index.
  unsigned tile = first % panels;
  unsigned advance = stride / panels, advance_tile = stride % panels;
  for (unsigned ordinal = first / panels; ordinal < count;) {
    auto panel = inkling_load_expert_panel(rows, Index{ordinal}, routes, plan);
    loom::assume(tile < panels);
    unsigned column = tile * span;
    if (panel.count == Index{1}) {
      columns<gated, nvfp4, 1>(panel, column, input, weights, scales, output);
    } else if (nvfp4 && panel.count == Index{2}) {
      columns<gated, nvfp4, 2>(panel, column, input, weights, scales, output);
    } else {
      columns<gated, nvfp4, 8>(panel, column, input, weights, scales, output);
    }
    tile += advance_tile;
    bool carry = tile >= panels;
    if (carry) tile -= panels;
    ordinal += advance + unsigned(carry);
  }
}
}  // namespace

[[loom::kernel(sparse_grid)]] void inkling_routed_gate_global_nvfp4(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, const float* scales, BFloat* result) {
  project<Projection::gate_up, Format::nvfp4>(epoch, routes, plan, activations, weights, scales, result);
}

[[loom::kernel(sparse_grid)]] void inkling_routed_down_global_nvfp4(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, const float* scales, BFloat* result) {
  project<Projection::down, Format::nvfp4>(epoch, routes, plan, activations, weights, scales, result);
}

[[loom::kernel(sparse_grid)]] void inkling_routed_gate_global_q8(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, BFloat* result) {
  project<Projection::gate_up, Format::q8_0>(epoch, routes, plan, activations, weights, 1.f, result);
}

[[loom::kernel(sparse_grid)]] void inkling_routed_down_global_q8(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, BFloat* result) {
  project<Projection::down, Format::q8_0>(epoch, routes, plan, activations, weights, 1.f, result);
}
