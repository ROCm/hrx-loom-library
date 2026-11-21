// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>

namespace kernel = loom::kernel;
using Index = loom::type::index;
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr unsigned rank = 64;
constexpr unsigned token_panel = 4;
constexpr unsigned threads = 256;
constexpr unsigned packets = 2304 / 4;
// A producer appends the row's inverse RMS in the first component of the trailer.
constexpr unsigned row_stride = packets + 1;

static kernel::configuration rank_grid(Index rows, unsigned compute_units) {
  unsigned count = static_cast<long long>(rows);
  unsigned panels = (count + token_panel - 1) / token_panel;
  unsigned tasks = panels * rank;
  unsigned resident = compute_units * 8;
  return {{tasks < resident ? tasks : resident, 1, 1}, {threads, 1, 1}};
}

template <unsigned Rows>
LOOM_INLINE void project_rows(unsigned count, unsigned first, unsigned column, const Float4* current, const Float4* message, const Float4* weights, float* result) {
  unsigned lane = kernel::workitem::id.x;
  float current_sums[Rows]{};
  float message_sums[Rows]{};
  for (unsigned packet = lane; packet < packets; packet += threads) {
    Float4 current_weight = weights[column * (2 * packets) + packet];
    Float4 message_weight = weights[column * (2 * packets) + packets + packet];
    [[loom::unroll]] for (unsigned i = 0; i < Rows; ++i) {
      if (Rows == 1 || first + i < count) {
        Float4 x = current[(first + i) * row_stride + packet];
        Float4 y = message[(first + i) * row_stride + packet];
        [[loom::unroll]] for (unsigned j = 0; j < 4; ++j) {
          current_sums[i] += x[j] * current_weight[j];
          message_sums[i] += y[j] * message_weight[j];
        }
      }
    }
  }
  [[loom::unroll]] for (unsigned i = 0; i < Rows; ++i) {
    unsigned row = first + i;
    if (Rows == 1 || row < count) {
      float partial = current_sums[i] * current[row * row_stride + packets][0] +
                      message_sums[i] * message[row * row_stride + packets][0];
      float sum = kernel::workgroup::reduce::addf(partial);
      if (lane == 0) result[row * rank + column] = sum;
    }
  }
}

// Each of the 64 outputs contracts a trained weight row against the two
// normalized 2,304-channel mixtures. Tokens in a panel share that weight row.
[[loom::kernel(rank_grid)]] void inkling_control_down(const unsigned* epoch, const Float4* current, const Float4* message, const Float4* weights, float* result) {
  unsigned rows = epoch[0];
  unsigned tasks = ((rows + token_panel - 1) / token_panel) * rank;
  for (unsigned task = kernel::workgroup::id.x; task < tasks; task += unsigned(kernel::workgroup::count.x)) {
    unsigned first = (task / rank) * token_panel;
    unsigned column = task % rank;
    if (rows - first == 1)
      project_rows<1>(rows, first, column, current, message, weights, result);
    else
      project_rows<token_panel>(rows, first, column, current, message, weights, result);
  }
}
