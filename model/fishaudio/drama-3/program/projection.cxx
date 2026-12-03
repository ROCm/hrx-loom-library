// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <stdfloat>

namespace k = loom::kernel;

namespace {
constexpr unsigned threads = 64;
k::configuration launch(unsigned outputs, unsigned panels, unsigned z) {
  unsigned budget = 4096 / (panels ? panels : 1);
  return {{outputs < budget ? outputs : budget, panels, z}, {threads, 1, 1}};
}

struct BlockQ8 {
  _Float16 scale;
  signed char codes[32];
};
static_assert(sizeof(BlockQ8) == 34);

template<class W>
[[loom::inline]] float coefficient(const W* weight, unsigned index) {
  return float(weight[index]);
}

[[loom::inline]] float coefficient(const BlockQ8* weight, unsigned index) {
  const BlockQ8& block = weight[index / 32];
  return float(block.scale) * float(block.codes[index % 32]);
}

// Four prompt or decode rows reuse each weight in registers. The last panel
// masks missing rows. A single-row call has one accumulator and no tail.
template<unsigned Rows, class W>
[[loom::inline]] void project(const float* x, const W* weights, float* y, unsigned rows,
                              unsigned inputs, unsigned outputs, unsigned first, unsigned gap) {
  unsigned row = k::workgroup::id.y * Rows;
  unsigned lane = k::workitem::id.x;
  for (unsigned column = k::workgroup::id.x; column < outputs; column += k::workgroup::count.x) {
    unsigned weight = (first + column + (column ? gap : 0)) * inputs;
    float sum[Rows] = {};
    for (unsigned d = lane; d < inputs; d += threads) {
      float w = coefficient(weights, weight + d);
      [[loom::unroll]] for (unsigned j = 0; j < Rows; ++j) {
        if (Rows == 1 || row + j < rows) sum[j] += w * x[(row + j) * inputs + d];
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
                             unsigned rows, unsigned inputs, unsigned outputs, unsigned first, unsigned gap) {
  if (rows == 1) project<1>(input, weight, output, rows, inputs, outputs, first, gap);
  else project<4>(input, weight, output, rows, inputs, outputs, first, gap);
}
}

#define FISH_PROJECTION(name, type) \
  extern "C" [[loom::kernel(launch), loom::fastmath]] void name(const float* input, const type* weight, \
      float* output, unsigned rows, unsigned inputs, unsigned outputs, unsigned first, unsigned gap) { \
    panels(input, weight, output, rows, inputs, outputs, first, gap); \
  }

FISH_PROJECTION(fish_project_f16, _Float16)
FISH_PROJECTION(fish_project_bf16, std::bfloat16_t)
FISH_PROJECTION(fish_project_f32, float)
FISH_PROJECTION(fish_project_q8, BlockQ8)
#undef FISH_PROJECTION
