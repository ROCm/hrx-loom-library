// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "controller_weights.h"
#include "depth.h"
#include "motif/tensor/matrix_wmma.h"

#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
using Index = loom::type::index;
using inkling::controller::BFloat4;
using inkling::controller::load;
using Float4 = float __attribute__((ext_vector_type(4)));

// Complete 16-row fragments amortize the matrix schedule for longer packets.
LOOM_INLINE static bool use_matrix(unsigned rows, bool available) { return available && rows >= 48; }

constexpr unsigned rank = 64;
constexpr unsigned token_panel = 4;
constexpr unsigned threads = 256;
using inkling::depth::channels;
constexpr unsigned packets = channels / 4;
constexpr unsigned row_stride = inkling::depth::mixture_stride / 4;

[[loom::inline]] Index inkling_control_panel_groups(Index rows, unsigned compute_units, bool matrix) {
  unsigned count = static_cast<long long>(rows);
  unsigned panels = (count + token_panel - 1) / token_panel;
  unsigned tasks = panels * rank;
  unsigned resident = compute_units * 8;
  return Index(use_matrix(count, matrix) ? 0u : (tasks < resident ? tasks : resident));
}

template <unsigned Rows>
LOOM_INLINE void project_rows(unsigned count, unsigned first, unsigned column, const Float4* current, const Float4* message, const void* weights, float* result) {
  unsigned lane = kernel::workitem::id.x;
  float current_sums[Rows]{};
  float message_sums[Rows]{};
  for (unsigned packet = lane; packet < packets; packet += threads) {
    Float4 current_weight = load<Float4, BFloat4>(weights, column * (2 * packets) + packet);
    Float4 message_weight = load<Float4, BFloat4>(weights, column * (2 * packets) + packets + packet);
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
LOOM_DEVICE [[loom::inline]] void inkling_control_down_rows(const unsigned* epoch, const Float4* current, const Float4* message, const void* weights, float* result) {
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

namespace matrix = tensor::matrix::wave32;
using Word16 = unsigned __attribute__((ext_vector_type(16)));
using Float16 = float __attribute__((ext_vector_type(16)));
using Operand = matrix::BFloat16x16;
using Sum = matrix::Accumulator;
// Four waves reduce independent 16-channel blocks before the final rank sum.
constexpr unsigned reduction_waves = 4;
constexpr unsigned matrix_packets = channels / 16;

struct TileGroups {
  // Rank-column groups across each sixteen-token tile.
  Index columns;
  // Resident row tiles before the kernel loops over the next stripe.
  Index rows;
};

// Each row tile has four independent 16-column outputs. Share inputs between
// neighbors once the row tiles can occupy the machine with the narrower grid.
[[loom::inline]] TileGroups inkling_control_tile_groups(Index rows, unsigned units, bool matrix) {
  unsigned count = static_cast<long long>(rows), tiles = (count + 15) / 16;
  unsigned groups = tiles * 3 >= units ? 2u : 4u;
  unsigned resident = units * 8 / groups;
  return {Index(use_matrix(count, matrix) ? groups : 0u), Index(tiles < resident ? tiles : resident)};
}

namespace {
struct Components {
  // Rounded BF16 part.
  Operand leading;
  // Rounded first residual.
  Operand middle;
  // Rounded second residual.
  Operand trailing;
};

LOOM_INLINE Components decompose(Float16 x) {
  Operand leading = loom::convert<Operand>(x);
  Float16 rest = x - loom::convert<Float16>(leading);
  Operand middle = loom::convert<Operand>(rest);
  return {leading, middle, loom::convert<Operand>(rest - loom::convert<Float16>(middle))};
}

LOOM_INLINE Float16 load_input(const Float4* row, unsigned block) {
  const Float4* packet = row + block * 4;
  return loom::vector::concat<0, Float16>(packet[0], packet[1], packet[2], packet[3]);
}

LOOM_INLINE Sum dot(Components x, Float16 weights, Sum sum) {
  Operand leading = loom::convert<Operand>(weights);
  unsigned bits = loom::vector::reduce::ori(loom::vector::bitcast<Word16>(weights), 0u);
  Sum correction = matrix::multiply(x.trailing, leading, {});
  // Exact BF16 weights need only the three activation terms. A possible
  // exceptional lane retains the full decomposition, including Inf - Inf.
  bool residual = (bits & 65535u) != 0;
  bool exceptional = (bits & 0x7f800000u) == 0x7f800000u;
  if (kernel::subgroup::vote::any(residual || exceptional)) {
    Float16 rest = weights - loom::convert<Float16>(leading);
    Operand middle = loom::convert<Operand>(rest);
    Operand trailing = loom::convert<Operand>(rest - loom::convert<Float16>(middle));
    correction = matrix::multiply(x.middle, middle, correction);
    correction = matrix::multiply(x.leading, trailing, correction);
    correction = matrix::multiply(x.middle, leading, correction);
    correction = matrix::multiply(x.leading, middle, correction);
  } else {
    correction = matrix::multiply(x.middle, leading, correction);
  }
  return matrix::multiply(x.leading, leading, sum) + correction;
}

LOOM_INLINE Sum normalize(Sum current_sum, Sum message_sum, const Float4* current, const Float4* message, unsigned first, unsigned lane, unsigned rows) {
  Sum value{};
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
    unsigned row = matrix::row(first, lane / 16, i), safe = row < rows ? row : rows - 1;
    value[i] = current_sum[i] * current[safe * row_stride + packets][0] + message_sum[i] * message[safe * row_stride + packets][0];
  }
  return value;
}

LOOM_INLINE void publish(Sum partial, Sum* values, float* result, unsigned first, unsigned column, unsigned lane, unsigned rows) {
  Sum sum = (partial + values[32]) + (values[64] + values[96]);
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
    unsigned row = matrix::row(first, lane / 16, i);
    if (row < rows) result[row * rank + column] = sum[i];
  }
}

template <unsigned Columns>
LOOM_INLINE void project_tiles(unsigned rows, const Float4* current, const Float4* message, const void* weights, Sum* partial, float* result) {
  unsigned lane = kernel::subgroup::lane_id(), part = kernel::subgroup::id();
  unsigned column = kernel::workgroup::id.x * Columns * 16 + lane % 16;
  for (unsigned tile = kernel::workgroup::id.y; tile < (rows + 15) / 16; tile += unsigned(kernel::workgroup::count.y)) {
    unsigned first = tile * 16;
    unsigned input_row = first + lane % 16 < rows ? first + lane % 16 : rows - 1;
    Sum current_first{}, message_first{}, current_second{}, message_second{};
    for (unsigned k = part; k < matrix_packets; k += reduction_waves) {
      Components x = decompose(load_input(current + input_row * row_stride, k));
      current_first = dot(x, load<Float16, Operand>(weights, column * (2 * matrix_packets) + k), current_first);
      if constexpr (Columns > 1) current_second = dot(x, load<Float16, Operand>(weights, (column + 16) * (2 * matrix_packets) + k), current_second);
      Components m = decompose(load_input(message + input_row * row_stride, k));
      message_first = dot(m, load<Float16, Operand>(weights, column * (2 * matrix_packets) + matrix_packets + k), message_first);
      if constexpr (Columns > 1) message_second = dot(m, load<Float16, Operand>(weights, (column + 16) * (2 * matrix_packets) + matrix_packets + k), message_second);
    }
    unsigned slot = part * 32 + lane;
    Sum first_values = normalize(current_first, message_first, current, message, first, lane, rows);
    partial[slot] = first_values;
    Sum second_values{};
    if constexpr (Columns > 1) {
      second_values = normalize(current_second, message_second, current, message, first, lane, rows);
      partial[reduction_waves * 32 + slot] = second_values;
    }
    kernel::workgroup::barrier();
    if (part == 0) {
      publish(first_values, partial + lane, result, first, column, lane, rows);
      if constexpr (Columns > 1) publish(second_values, partial + reduction_waves * 32 + lane, result, first, column + 16, lane, rows);
    }
    kernel::workgroup::barrier();
  }
}
}  // namespace

LOOM_DEVICE [[loom::inline]] void inkling_control_down_tiles(const unsigned* epoch, const Float4* current, const Float4* message, const void* weights, float* result) {
  Sum* partial = loom::buffer::alloca<Sum, loom::memory_space::workgroup, alignof(Sum)>(2 * reduction_waves * 32);
  if (kernel::workgroup::count.x == 2) {
    project_tiles<2>(epoch[0], current, message, weights, partial, result);
  } else {
    project_tiles<1>(epoch[0], current, message, weights, partial, result);
  }
}
