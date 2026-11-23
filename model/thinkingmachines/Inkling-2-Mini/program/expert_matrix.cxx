// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "matrix_fragment.h"
#include "motif/format/ggml/nvfp4_bf16.h"

#include <loomcxx/math.h>
#include <loomcxx/numeric.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace kernel = loom::kernel;
namespace matrix = inkling::matrix;
namespace approx = loom::scalar::approximate;
namespace fragment = loom::vector::fragment;
using BFloat = matrix::BFloat;
using Operand = matrix::Operand;
using Sum = matrix::Accumulator;
using Index = loom::type::index;
using Offset = loom::type::offset;
using Weights = ggml::nvfp4::Buffer;
using ggml::nvfp4::Packet;

namespace {
constexpr unsigned experts = 128;
constexpr unsigned choices = 8;
constexpr unsigned hidden = 2304;
constexpr unsigned intermediate = 1152;
constexpr unsigned panel = 64;
constexpr unsigned stride = 72;

struct ActivationOrigin {
  // Source row after resolving the routed assignment.
  Index token;
  // First reduction channel of the sixteen-element load.
  Index channel;
};

struct Accumulators {
  // First tile of sixteen assignments.
  Sum first;
  // Next sixteen assignments in the same wave.
  Sum second;
  // Up-projection for the first sixteen assignments when computing SwiGLU.
  Sum first_up;
  // Up-projection for the next sixteen assignments.
  Sum second_up;
};

LOOM_INLINE unsigned minimum(unsigned a, unsigned b) { return a < b ? a : b; }

LOOM_INLINE void synchronize() {
  kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
}

LOOM_INLINE float swiglu(float gate, float up) {
  float sigmoid = 1.0f / (1.0f + approx::expf(-gate));
  float g = 4.0f * approx::tanhf(gate * 0.25f);
  float u = 25.0f * approx::tanhf(up * 0.04f);
  return (g * sigmoid) * u;
}

// Each subgroup computes sixteen columns. Both sets of sixteen assignments
// reuse each weight fragment before the next K16 is read from workgroup memory.
template <bool Gate, bool Second, class Native, class Input, class Right>
LOOM_INLINE Accumulators accumulate(Input input, Right weight, Right up, unsigned row, unsigned column, Accumulators sums) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  [[loom::unroll]] for (unsigned k = 0; k < panel; k += 16) {
    Native a = fragment::load<fragment::role::lhs, Native>(input, {row, k}, tile);
    Native b = fragment::load<fragment::role::rhs, Native>(weight, {k, column}, tile);
    sums.first = loom::vector::mma(a, b, fragment::attach<fragment::role::init>(sums.first, tile));
    Native a_next{};
    if constexpr (Second) {
      a_next = fragment::load<fragment::role::lhs, Native>(input, {row + 16, k}, tile);
      sums.second = loom::vector::mma(a_next, b, fragment::attach<fragment::role::init>(sums.second, tile));
    }
    if constexpr (Gate) {
      Native b_up = fragment::load<fragment::role::rhs, Native>(up, {k, column}, tile);
      sums.first_up = loom::vector::mma(a, b_up, fragment::attach<fragment::role::init>(sums.first_up, tile));
      if constexpr (Second) sums.second_up = loom::vector::mma(a_next, b_up, fragment::attach<fragment::role::init>(sums.second_up, tile));
    }
  }
  return sums;
}

template <bool Gate, bool Second, class Input, class Right>
LOOM_INLINE Accumulators consume(Input input, Right weight, Right up, unsigned row, unsigned column, Accumulators sums) {
  if (matrix::split_k()) return accumulate<Gate, Second, matrix::HalfOperand>(input, weight, up, row, column, sums);
  return accumulate<Gate, Second, Operand>(input, weight, up, row, column, sums);
}

template <bool Gate, class Output>
LOOM_INLINE void publish(Output output, const unsigned* routes, unsigned count, unsigned rows, unsigned first, unsigned column, Sum sum, Sum sum_up, float scale) {
  auto values = loom::convert<matrix::HalfOperand>(sum * scale);
  auto up = loom::convert<matrix::HalfOperand>(sum_up * scale);
  unsigned step = matrix::word(matrix::layout().element_stride);
  unsigned start = matrix::row(first, unsigned(kernel::subgroup::lane_id()) / 16, 0);
  unsigned end = minimum(count, start + 8 * step);
  for (unsigned i = start; i < end; i += step) {
    unsigned record = routes[i];
    loom::assume(record < rows * choices);
    unsigned element = (i - start) / step;
    BFloat v = values[element];
    if constexpr (Gate) v = BFloat(swiglu(float(v), float(up[element])));
    output[record, column] = v;
  }
}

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
  unsigned column = group * panel + wave_column + unsigned(kernel::subgroup::lane_id()) % 16;
  unsigned rows = epoch[0], count = plan[expert];
  loom::assume(rows > 0u);
  loom::assume(rows <= 1048576u);
  loom::assume(count <= rows);
  const unsigned* routes = plan + experts + expert * rows;
  // Gate/up gathers token rows. Down consumes the intermediate at the original
  // token/choice slot, which is also where both kernels publish their results.
  unsigned input_rows = Gate ? rows : choices * rows;
  auto input = loom::buffer::view<loom::type::dynamic, k>(acts, {input_rows});
  auto output = loom::buffer::view<loom::type::dynamic, n>(result, {rows * choices});
  unsigned weight_row = expert * hidden + group * panel + producer;
  Offset primary{weight_row * row_bytes}, secondary{(weight_row + intermediate) * row_bytes};
  auto codebook = ggml_nvfp4_bf16_codebook();
  float scale = scales[expert];

  BFloat* other = weight_rows + (Gate ? panel * stride : 0);
  auto input_tile = loom::buffer::view<panel, stride>(activations, {});
  auto weight_tile = loom::buffer::view<panel, stride>(weight_rows, {});
  auto up_tile = loom::buffer::view<panel, stride>(other, {});
  auto transpose = loom::encoding::layout::strided(1u, stride);
  auto right = loom::buffer::view<panel, panel>(weight_rows, {}, transpose);
  auto right_up = loom::buffer::view<panel, panel>(other, {}, transpose);
  for (unsigned chunk = 0; chunk < count; chunk += panel) {
    // Duplicate the last real source row into the inactive tail of the tile.
    // All waves reach both barriers, and only occupied assignments store.
    unsigned record = routes[minimum(chunk + producer, count - 1)];
    loom::assume(record < choices * rows);
    Index token{Gate ? record / choices : record};
    Index bound = loom::view::dim<0>(input);
    loom::assume(loom::predicate::ge(token, 0));
    loom::assume(loom::predicate::lt(token, bound));
    Operand current = loom::vector::load<Operand>(input, ActivationOrigin{token, Index{16 * part}});
    Packet first = ggml_nvfp4_load_chunk16(weights, primary, Index{part});
    Packet second{};
    if constexpr (Gate) second = ggml_nvfp4_load_chunk16(weights, secondary, Index{part});
    Accumulators sums{};
    unsigned base = chunk + wave_row;
    for (unsigned block = 0; block < blocks; ++block) {
      unsigned next_packet = minimum(block + 1, blocks - 1) * 4 + part;
      Operand next = loom::vector::load<Operand>(input, ActivationOrigin{token, Index{16 * next_packet}});
      Packet next_first = ggml_nvfp4_load_chunk16(weights, primary, Index{next_packet});
      Packet next_second{};
      if constexpr (Gate) next_second = ggml_nvfp4_load_chunk16(weights, secondary, Index{next_packet});
      loom::vector::store(current, input_tile, {producer, 16 * part});
      loom::vector::store(ggml_nvfp4_scaled_bf16(codebook, first.scale, first.codes), weight_tile, {producer, 16 * part});
      if constexpr (Gate) loom::vector::store(ggml_nvfp4_scaled_bf16(codebook, second.scale, second.codes), up_tile, {producer, 16 * part});
      synchronize();
      if (base + 16 < count) {
        sums = consume<Gate, true>(input_tile, right, right_up, wave_row, wave_column, sums);
      } else if (base < count) {
        sums = consume<Gate, false>(input_tile, right, right_up, wave_row, wave_column, sums);
      }
      synchronize();
      current = next;
      first = next_first;
      if constexpr (Gate) second = next_second;
    }
    publish<Gate>(output, routes, count, rows, base, column, sums.first, sums.first_up, scale);
    publish<Gate>(output, routes, count, rows, base + 16, column, sums.second, sums.second_up, scale);
  }
}

static kernel::configuration gate_grid(bool matrix) { return {{matrix ? intermediate / panel : 0, experts, 1}, {256, 1, 1}}; }
static kernel::configuration down_grid(bool matrix) { return {{matrix ? hidden / panel : 0, experts, 1}, {256, 1, 1}}; }
}  // namespace

[[loom::kernel(gate_grid)]] void inkling_routed_gate_matrix(const unsigned* epoch, const unsigned* plan, const BFloat* acts, Weights weights, const float* scales, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride];
  LOOM_WORKGROUP alignas(64) BFloat weight_rows[2 * panel * stride];
  project<true>(epoch, plan, acts, weights, scales, out, activations, weight_rows);
}

[[loom::kernel(down_grid)]] void inkling_routed_down_matrix(const unsigned* epoch, const unsigned* plan, const BFloat* acts, Weights weights, const float* scales, BFloat* out) {
  LOOM_WORKGROUP alignas(64) BFloat activations[panel * stride];
  LOOM_WORKGROUP alignas(64) BFloat weight_rows[panel * stride];
  project<false>(epoch, plan, acts, weights, scales, out, activations, weight_rows);
}
