// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <stdfloat>

namespace k = loom::kernel;

namespace {
constexpr unsigned threads = 64;

constexpr unsigned prompt_rows = 8;
constexpr unsigned short_rows = 4;

[[loom::inline]] static inline fish::Configuration column_grid(unsigned rows, unsigned outputs) {
  unsigned panels = (rows + prompt_rows - 1) / prompt_rows;
  return {{fish::bounded(outputs, panels), panels, 1}, {threads, 1, 1}};
}

static inline fish::Configuration projection_grid(unsigned rows, unsigned outputs, unsigned) {
  return column_grid(rows, outputs);
}

static inline fish::Configuration expert_gate_grid(unsigned rows, unsigned experts, unsigned) {
  return column_grid(rows, experts + 1);
}

// A panel reads a coefficient once for all its rows. Missing tail rows read
// the first live row and never publish a result. Selecting their addresses
// before the dot keeps the input loop uniform even on a partial panel.
template<unsigned Rows, class W>
[[loom::inline]] void project(const float* x, const W* weights, float* y, unsigned rows,
                              unsigned inputs, unsigned outputs, unsigned first_column, unsigned column_step) {
  unsigned row = k::workgroup::id.y * Rows;
  unsigned lane = k::workitem::id.x;
  unsigned origins[Rows];
  [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
    unsigned source = Rows == 1 || row + j < rows ? row + j : row;
    origins[j] = source * inputs;
  }
  for (unsigned column = first_column; column < outputs; column += column_step) {
    unsigned weight = column * inputs;
    float sum[Rows] = {};
    // A single row exposes independent loads across its input width. Larger
    // panels already reuse each load across several independent row sums.
    constexpr unsigned stripes = Rows == 1 ? 16 : 4;
    constexpr unsigned panel_width = stripes * threads;
    unsigned full_width = inputs - inputs % panel_width;
    auto accumulate = [&](unsigned d) {
      float w = float(weights[weight + d]);
      [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
        sum[j] += w * x[origins[j] + d];
      }
    };
    for (unsigned base = 0; base < full_width; base += panel_width) {
      [[loom::unroll]] for (unsigned packet = 0; packet < stripes; ++packet)
        accumulate(base + packet * threads + lane);
    }
    unsigned remaining = inputs - full_width;
    for (unsigned d = lane; d < remaining; d += threads)
      accumulate(full_width + d);
    [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
      float result = k::workgroup::reduce::addf(sum[j]);
      if (lane == 0 && (Rows == 1 || row + j < rows))
        y[(row + j) * outputs + column] = result;
    }
  }
}

template<class W>
[[loom::inline]] void panels(const float* input, const W* weight, float* output,
                             unsigned rows, unsigned inputs, unsigned outputs, unsigned first_column, unsigned column_step) {
  if (rows == 1) project<1>(input, weight, output, rows, inputs, outputs, first_column, column_step);
  else if (rows <= short_rows) project<short_rows>(input, weight, output, rows, inputs, outputs, first_column, column_step);
  else project<prompt_rows>(input, weight, output, rows, inputs, outputs, first_column, column_step);
}
}

extern "C" [[loom::kernel(projection_grid), loom::fastmath]]
void fish_project_bf16(const float* input, const std::bfloat16_t* weights, float* output,
                       const unsigned* cohort, unsigned inputs, unsigned outputs) {
  panels(input, weights, output, cohort[0], inputs, outputs, k::workgroup::id.x, k::workgroup::count.x);
}

// Each panel scores the routed experts and the shared expert on the same
// normalized rows. The last workgroup owns the shared score. The others
// stride over routed experts when a large prompt caps the grid width.
extern "C" [[loom::kernel(expert_gate_grid), loom::fastmath]]
void fish_project_expert_gates(const float* input, const std::bfloat16_t* router, float* scores, const unsigned* cohort,
                               unsigned inputs, unsigned experts, const std::bfloat16_t* shared_gate, float* shared_score) {
  unsigned group = k::workgroup::id.x;
  unsigned route_groups = k::workgroup::count.x - 1;
  bool shared = group == route_groups;
  panels(input, shared ? shared_gate : router, shared ? shared_score : scores, cohort[0], inputs,
         shared ? 1u : experts, shared ? 0u : group, shared ? 1u : route_groups);
}
