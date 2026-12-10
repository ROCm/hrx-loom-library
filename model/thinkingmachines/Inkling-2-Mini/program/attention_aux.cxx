// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/tensor/matrix_wmma.h"

#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
namespace matrix = tensor::matrix::wave32;
using BFloat = std::bfloat16_t;
using BFloat4 = BFloat __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr unsigned channels = 2304;
constexpr unsigned sink_columns = 24;
constexpr unsigned tap_columns = 32;
constexpr unsigned output_columns = sink_columns + 2 * tap_columns;
constexpr unsigned threads = 128;

static kernel::configuration auxiliary_grid(unsigned rows, unsigned compute_units) {
  unsigned tasks = rows >= 64 ? ((rows + 15) / 16) * 6 : ((rows + 3) / 4) * output_columns;
  unsigned resident = compute_units * 8;
  return {{tasks < resident ? tasks : resident, 1, 1}, {threads, 1, 1}};
}

// Sliding attention reads only the 24 sinks. A full-attention visit also uses
// the 32 key and 32 value convolution taps. All originate in trained BF16
// matrices and round to BF16 once after contracting the hidden dimension.
[[loom::kernel(auxiliary_grid)]] void inkling_attention_aux(bool full, const unsigned* epoch, const BFloat* query, const BFloat* key, const BFloat* value, const BFloat* sink, const BFloat* key_taps, const BFloat* value_taps, BFloat* output) {
  unsigned rows = epoch[0];
  if (rows >= 64) {
    LOOM_WORKGROUP matrix::Accumulator partials[threads];
    unsigned wave = kernel::subgroup::id(), lane = kernel::subgroup::lane_id();
    unsigned column = lane % 16, half = lane / 16, panels = full ? 6 : 2;
    for (unsigned task = kernel::workgroup::id.x; task < ((rows + 15) / 16) * panels; task += unsigned(kernel::workgroup::count.x)) {
      unsigned first = 16 * (task / panels), panel = task % panels;
      unsigned local = (panel % 2) * 16 + column;
      bool valid_column = panel >= 2 || local < sink_columns;
      const BFloat* input = panel < 2 ? query : (panel < 4 ? key : value);
      const BFloat* weights = panel < 2 ? sink : (panel < 4 ? key_taps : value_taps);
      unsigned input_row = first + column < rows ? first + column : rows - 1;
      const auto* x = reinterpret_cast<const matrix::BFloat16x16*>(input) + input_row * (channels / 16);
      const auto* w = reinterpret_cast<const matrix::BFloat16x16*>(weights) + (valid_column ? local : 0) * (channels / 16);
      matrix::Accumulator sum{};
      for (unsigned packet = wave; packet < channels / 16; packet += 4) sum = matrix::multiply(x[packet], w[packet], sum);
      partials[wave * 32 + lane] = sum;
      kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
      if (wave == 0 && valid_column) {
        sum += partials[32 + lane];
        sum += partials[64 + lane];
        sum += partials[96 + lane];
        unsigned destination = panel < 2 ? local : (panel < 4 ? sink_columns + local : sink_columns + tap_columns + local);
        [[loom::unroll]] for (unsigned element = 0; element < 8; ++element) {
          unsigned row = matrix::row(first, half, element);
          if (row < rows) output[row * output_columns + destination] = BFloat(sum[element]);
        }
      }
      kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
    }
    return;
  }
  unsigned columns = full ? output_columns : sink_columns;
  unsigned lane = kernel::workitem::id.x;
  for (unsigned task = kernel::workgroup::id.x; task < ((rows + 3) / 4) * columns; task += unsigned(kernel::workgroup::count.x)) {
    unsigned column = task % columns, first = (task / columns) * 4;
    bool is_sink = column < sink_columns, is_key = column < sink_columns + tap_columns;
    const auto* x = reinterpret_cast<const BFloat4*>(is_sink ? query : (is_key ? key : value));
    const auto* w = reinterpret_cast<const BFloat4*>(is_sink ? sink : (is_key ? key_taps : value_taps));
    unsigned local = is_sink ? column : (is_key ? column - sink_columns : column - sink_columns - tap_columns);
    Float4 sums[4]{};
    for (unsigned packet = lane; packet < channels / 4; packet += threads) {
      Float4 weight = loom::convert<Float4>(w[local * (channels / 4) + packet]);
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
        if (first + i < rows) sums[i] += weight * loom::convert<Float4>(x[(first + i) * (channels / 4) + packet]);
      }
    }
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
      if (first + i < rows) {
        Float4 s = sums[i];
        float total = kernel::workgroup::reduce::addf(s[0] + s[1] + s[2] + s[3]);
        if (lane == 0) output[(first + i) * output_columns + column] = BFloat(total);
      }
    }
  }
}
