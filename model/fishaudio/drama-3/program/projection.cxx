// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <stdfloat>

namespace k = loom::kernel;

namespace {
constexpr unsigned threads = 64;

constexpr unsigned prompt_rows = 8;
constexpr unsigned short_rows = 4;

static inline fish::Configuration projection_grid(unsigned rows, unsigned outputs, unsigned) {
  unsigned panels = (rows + prompt_rows - 1) / prompt_rows;
  return {{fish::bounded(outputs, panels), panels, 1}, {threads, 1, 1}};
}

// A panel reads a coefficient once for all its rows. Missing tail rows read
// the first live row and never publish a result. Selecting their addresses
// before the dot keeps the input loop uniform even on a partial panel.
template<unsigned Rows, class W>
[[loom::inline]] void project(const float* x, const W* weights, float* y, unsigned rows,
                              unsigned inputs, unsigned outputs) {
  unsigned row = k::workgroup::id.y * Rows;
  unsigned lane = k::workitem::id.x;
  unsigned origins[Rows];
  [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
    unsigned source = Rows == 1 || row + j < rows ? row + j : row;
    origins[j] = source * inputs;
  }
  for (unsigned column = k::workgroup::id.x; column < outputs; column += k::workgroup::count.x) {
    unsigned weight = column * inputs;
    float sum[Rows] = {};
    for (unsigned d = lane; d < inputs; d += threads) {
      float w = float(weights[weight + d]);
      [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
        sum[j] += w * x[origins[j] + d];
      }
    }
    [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
      float result = k::workgroup::reduce::addf(sum[j]);
      if (lane == 0 && (Rows == 1 || row + j < rows))
        y[(row + j) * outputs + column] = result;
    }
  }
}

template<class W>
[[loom::inline]] void panels(const float* input, const W* weight, float* output,
                             unsigned rows, unsigned inputs, unsigned outputs) {
  if (rows == 1) project<1>(input, weight, output, rows, inputs, outputs);
  else if (rows <= short_rows) project<short_rows>(input, weight, output, rows, inputs, outputs);
  else project<prompt_rows>(input, weight, output, rows, inputs, outputs);
}
}

#define FISH_PROJECTION(name, type) \
  extern "C" [[loom::kernel(projection_grid), loom::fastmath]] void name(const float* input, const type* weight, \
      float* output, const unsigned* cohort, unsigned inputs, unsigned outputs) { \
    panels(input, weight, output, cohort[0], inputs, outputs); \
  }

FISH_PROJECTION(fish_project_bf16, std::bfloat16_t)
FISH_PROJECTION(fish_project_f32, float)
#undef FISH_PROJECTION
