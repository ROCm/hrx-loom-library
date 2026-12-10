// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert_matrix.h"
#include "motif/format/ggml/q8_0.h"
#include "motif/linear/ggml/routed_block_matrix.h"

#include <loomcxx/command.h>

namespace kernel = loom::kernel;
namespace matrix = tensor::matrix::wave32;
namespace expert = inkling::expert;
namespace t = loom::type;
using BFloat = std::bfloat16_t;
using Weights = ggml::q8_0::Buffer;
using Panel = t::view<t::shape<expert::panel, expert::stride>, BFloat>;
using Transposed = t::view<t::shape<expert::panel, expert::panel>, BFloat, t::encoding<loom::encoding::role::layout, 2>>;
using Scales = float __attribute__((ext_vector_type(2)));
using Floats = float __attribute__((ext_vector_type(16)));

// A K64 panel contains two separately scaled K32 blocks. The fragment
// applies each scale in FP32 after accumulating its two K16 products.
matrix::Accumulator inkling_accumulate_q8_fragment(Panel inputs, Transposed weights, t::index column, Scales scales, t::index row, matrix::Accumulator prior);

namespace {
using expert::choices;
using expert::hidden;
using expert::intermediate;
using expert::panel;
using expert::stride;

LOOM_INLINE void stage(Weights weights, unsigned origin, unsigned block, unsigned producer, unsigned part, Panel destination, float* scales) {
  auto packet = ggml_q8_0_load_row_chunk16(weights, t::offset{origin}, t::index{block * 4 + part});
  auto codes = loom::convert<matrix::BFloat16x16>(loom::convert<Floats>(packet.coefficients));
  loom::vector::store(codes, destination, {producer, 16 * part});
  if (part % 2 == 0) scales[producer * 2 + part / 2] = packet.scale;
}

template <bool Gate>
LOOM_INLINE expert::Products consume(Panel input, Transposed weights, Transposed up, unsigned column, unsigned row, Scales scales, Scales up_scales, expert::Products prior) {
  prior.first = inkling_accumulate_q8_fragment(input, weights, t::index{column}, scales, t::index{row}, prior.first);
  if constexpr (Gate) prior.second = inkling_accumulate_q8_fragment(input, up, t::index{column}, up_scales, t::index{row}, prior.second);
  return prior;
}

template <bool Gate>
LOOM_INLINE void project(const unsigned* epoch, const unsigned* plan, const BFloat* source, Weights weights, BFloat* result, BFloat* activations, BFloat* coefficients, float* scales) {
  constexpr unsigned k = Gate ? hidden : intermediate;
  constexpr unsigned n = Gate ? intermediate : hidden;
  constexpr unsigned row_bytes = k / 32 * 34;
  unsigned thread = kernel::workitem::id.x, producer = thread / 4, part = thread % 4;
  unsigned wave = kernel::subgroup::id(), wave_row = wave / 4 * 32, wave_column = wave % 4 * 16;
  unsigned column = wave_column + unsigned(kernel::subgroup::lane_id()) % 16;
  unsigned first_column = unsigned(kernel::workgroup::id.x) * panel;
  unsigned expert_id = kernel::workgroup::id.y;
  auto routes = expert::assignments(epoch, plan, expert_id);
  auto input = loom::buffer::view<t::dynamic, k>(source, {Gate ? routes.rows : choices * routes.rows});
  auto output = loom::buffer::view<t::dynamic, n>(result, {choices * routes.rows});
  unsigned origin = (expert_id * hidden + first_column + producer) * row_bytes;
  auto input_panel = loom::buffer::view<panel, stride>(activations, {});
  auto weight_panel = loom::buffer::view<panel, stride>(coefficients, {});
  BFloat* secondary = Gate ? coefficients + panel * stride : coefficients;
  auto up_panel = loom::buffer::view<panel, stride>(secondary, {});
  auto transpose = loom::encoding::layout::strided(1u, stride);
  auto right = loom::buffer::view<panel, panel>(coefficients, {}, transpose);
  auto up = loom::buffer::view<panel, panel>(secondary, {}, transpose);
  for (unsigned chunk = 0; chunk < routes.count; chunk += panel) {
    t::index token = expert::input_row<Gate>(routes, chunk + producer, input);
    expert::Products first{}, second{};
    unsigned base = chunk + wave_row;
    for (unsigned block = 0; block < k / panel; ++block) {
      auto values = loom::vector::load<matrix::BFloat16x16>(input, expert::ActivationOrigin{token, t::index{block * panel + part * 16}});
      loom::vector::store(values, input_panel, {producer, part * 16});
      stage(weights, origin, block, producer, part, weight_panel, scales);
      if constexpr (Gate) stage(weights, origin + intermediate * row_bytes, block, producer, part, up_panel, scales + panel * 2);
      expert::synchronize();
      if (base < routes.count) {
        Scales scale = reinterpret_cast<const Scales*>(scales)[column];
        Scales up_scale{};
        if constexpr (Gate) up_scale = reinterpret_cast<const Scales*>(scales)[panel + column];
        first = consume<Gate>(input_panel, right, up, wave_column, wave_row, scale, up_scale, first);
        if (base + 16 < routes.count) second = consume<Gate>(input_panel, right, up, wave_column, wave_row + 16, scale, up_scale, second);
      }
      expert::synchronize();
    }
    expert::publish<Gate, false>(output, routes, base, first_column + column, first);
    expert::publish<Gate, false>(output, routes, base + 16, first_column + column, second);
  }
}

static kernel::configuration gate_grid(bool active) { return {{active ? intermediate / panel : 0, expert::experts, 1}, {256, 1, 1}}; }
static kernel::configuration wide_grid(bool active) { return {{active ? expert::hidden / 128 : 0, expert::experts, 1}, {256, 1, 1}}; }
static kernel::configuration down_grid(bool active) { return {{active ? hidden / panel : 0, expert::experts, 1}, {256, 1, 1}}; }
}  // namespace

[[loom::kernel(gate_grid)]] void inkling_routed_gate_q8_matrix(const unsigned* epoch, const unsigned* plan, const BFloat* input, Weights weights, BFloat* result) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride];
  LOOM_WORKGROUP alignas(64) BFloat coefficients[2 * panel * stride];
  LOOM_WORKGROUP alignas(64) float scales[2 * panel * 2];
  project<true>(epoch, plan, input, weights, result, activations, coefficients, scales);
}

[[loom::kernel(down_grid)]] void inkling_routed_down_q8_matrix(const unsigned* epoch, const unsigned* plan, const BFloat* input, Weights weights, BFloat* result) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride];
  LOOM_WORKGROUP alignas(64) BFloat coefficients[panel * stride];
  LOOM_WORKGROUP alignas(64) float scales[panel * 2];
  project<false>(epoch, plan, input, weights, result, activations, coefficients, scales);
}

// Each expert's compact list ends at its last readable slot. A partial panel
// borrows precisely the remaining IDs, including at the end of the allocation.
[[loom::kernel(wide_grid)]] static void inkling_routed_down_q8_wide(const unsigned* epoch, const unsigned* plan, ggml::routed::Input input, Weights weights, ggml::routed::Output output) {
  unsigned expert_id = kernel::workgroup::id.y;
  auto routes = expert::assignments(epoch, plan, expert_id);
  auto scratch = loom::buffer::root(loom::buffer::alloca<loom::memory_space::workgroup, 16>(ggml::routed::workspace(true)));
  t::index column{unsigned(kernel::workgroup::id.x) * 128};
  for (unsigned first = 0; first < routes.count; first += 128) {
    unsigned live = expert::minimum(routes.count - first, 128);
    auto members = loom::buffer::view<t::dynamic>(routes.slots + first, {live});
    ggml::routed::down_q8_bf16(t::index{expert::choices * routes.rows}, t::index{expert::intermediate}, t::index{expert::hidden}, t::index{expert_id}, column, t::index{live}, members, input, weights, output, scratch);
  }
}

// Compact epochs distribute each expert over more workgroups. Larger epochs
// reuse each packed tile across up to 128 rows. Exactly one grid has work
// when the caller selects matrix projection.
LOOM_COMMAND_PROGRAM void inkling_project_matrix_down_q8(bool matrix, t::index rows, [[loom::launch]] t::buffer<const unsigned> epoch, t::buffer<const unsigned> plan, ggml::routed::Input input, Weights weights, ggml::routed::Output output) {
  bool wide = rows >= t::index{256};
  kernel::launch<inkling_routed_down_q8_matrix>(kernel::workload(matrix && !wide), epoch, plan, input, weights, output);
  kernel::launch<inkling_routed_down_q8_wide>(kernel::workload(matrix && wide), epoch, plan, input, weights, output);
}
