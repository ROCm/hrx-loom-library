// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/target.h>
#include <stdfloat>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using Index = loom::type::index;
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr unsigned rank = 64;
constexpr unsigned channels = 2304;
// The two FP32 mixtures each have an additional four-float normalization trailer.
constexpr unsigned mixture_stride = channels + 4;
constexpr unsigned panel_rows = 16;
constexpr unsigned panel_columns = 32;
constexpr unsigned column_panels = channels / panel_columns;
constexpr unsigned rank_packets = rank / 4;
// One extra vector separates adjacent rank packets in the transposed weight tile.
constexpr unsigned weight_pitch = panel_columns + 1;
constexpr unsigned panel_threshold = 2 * panel_rows;

constexpr unsigned normalization_threads = 128;

static kernel::configuration normalization_grid(unsigned rows, unsigned compute_units) {
  unsigned budget = 4 * compute_units;
  return {{rows < budget ? rows : budget, 1, 1}, {normalization_threads, 1, 1}};
}

static kernel::configuration short_grid(Index live_rows, unsigned compute_units) {
  unsigned rows = static_cast<long long>(live_rows);
  unsigned groups = ((rows + 3) / 4) * (channels / 4);
  unsigned budget = 8 * compute_units;
  return {{rows >= panel_threshold ? 0 : (groups < budget ? groups : budget), 1, 1}, {4 * loom::target::subgroup::size(), 1, 1}};
}

static kernel::configuration panel_grid(Index live_rows, unsigned compute_units) {
  unsigned rows = static_cast<long long>(live_rows);
  unsigned groups = ((rows + panel_rows - 1) / panel_rows) * column_panels;
  unsigned budget = 8 * compute_units;
  return {{rows < panel_threshold ? 0 : (groups < budget ? groups : budget), 1, 1}, {128, 1, 1}};
}

LOOM_INLINE static float blend(float current, float message, float gain, float forget) {
  return (1.f - approximate::tanhf(forget)) * current + approximate::tanhf(gain) * message;
}

// Each subgroup contracts one output channel, sharing its two weight rows
// across up to four tokens. Even a single token exposes all 2,304 channels.
[[loom::kernel(short_grid)]] void inkling_control_up(const unsigned* epoch, const float* current, const float* message, const float* low, const float* gain, const float* forget, float* output) {
  unsigned rows = epoch[0];
  unsigned width = kernel::subgroup::size();
  unsigned lane = kernel::subgroup::lane_id();
  unsigned first_task = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = 4 * unsigned(kernel::workgroup::count.x);
  for (unsigned task = first_task; task < ((rows + 3) / 4) * channels; task += stride) {
    unsigned column = task % channels;
    unsigned first_row = (task / channels) * 4;
    Float4 gain_sum{}, forget_sum{};
    for (unsigned k = lane; k < rank; k += width) {
      float g = gain[column * rank + k];
      float f = forget[column * rank + k];
      [[loom::unroll]] for (unsigned r = 0; r < 4; ++r) {
        if (first_row + r < rows) {
          float x = low[(first_row + r) * rank + k];
          gain_sum[r] += g * x;
          forget_sum[r] += f * x;
        }
      }
    }
    gain_sum = kernel::subgroup::reduce::addf(gain_sum);
    forget_sum = kernel::subgroup::reduce::addf(forget_sum);
    if (lane == 0) {
      [[loom::unroll]] for (unsigned r = 0; r < 4; ++r) {
        unsigned row = first_row + r;
        if (row < rows) {
          unsigned offset = row * mixture_stride + column;
          output[row * channels + column] = blend(current[offset], message[offset], gain_sum[r], forget_sum[r]);
        }
      }
    }
  }
}

// Each lane owns one channel of four tokens. A workgroup loads its two
// trained weight panels once and retains them across successive token panels.
[[loom::kernel(panel_grid)]] void inkling_control_up_panel(const unsigned* epoch, const float* current, const float* message, const Float4* low, const Float4* gain, const Float4* forget, float* output) {
  auto* gain_panel = loom::buffer::alloca<Float4, loom::memory_space::workgroup, 16>(rank_packets * weight_pitch);
  auto* forget_panel = loom::buffer::alloca<Float4, loom::memory_space::workgroup, 16>(rank_packets * weight_pitch);
  auto* rank_panel = loom::buffer::alloca<Float4, loom::memory_space::workgroup, 16>(panel_rows * rank_packets);
  unsigned rows = epoch[0];
  unsigned row_panels = (rows + panel_rows - 1) / panel_rows;
  unsigned thread = kernel::workitem::id.x;
  unsigned group = kernel::workgroup::id.x;
  unsigned groups = kernel::workgroup::count.x;
  // Assign the first workgroup for every set of columns before assigning
  // another row shard. A smaller grid visits additional sets of columns.
  unsigned first_panel = group % column_panels;
  unsigned shards = (groups + column_panels - 1 - first_panel) / column_panels;
  for (unsigned panel = first_panel; panel < column_panels; panel += groups) {
    [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
      unsigned packet = part * 128 + thread;
      unsigned slot = (packet % rank_packets) * weight_pitch + packet / rank_packets;
      unsigned offset = panel * panel_columns * rank_packets + packet;
      gain_panel[slot] = gain[offset];
      forget_panel[slot] = forget[offset];
    }
    for (unsigned row_panel = group / column_panels; row_panel < row_panels; row_panel += shards) {
      [[loom::unroll]] for (unsigned part = 0; part < 2; ++part) {
        unsigned packet = part * 128 + thread;
        unsigned row = row_panel * panel_rows + packet / rank_packets;
        rank_panel[packet] = row < rows ? low[row * rank_packets + packet % rank_packets] : Float4{};
      }
      kernel::workgroup::barrier();
      unsigned column = thread % panel_columns;
      unsigned first_row = thread / panel_columns;
      float gain_sums[4]{};
      float forget_sums[4]{};
      for (unsigned k = 0; k < rank_packets; ++k) {
        Float4 g = gain_panel[k * weight_pitch + column];
        Float4 f = forget_panel[k * weight_pitch + column];
        [[loom::unroll]] for (unsigned r = 0; r < 4; ++r) {
          Float4 x = rank_panel[(first_row + 4 * r) * rank_packets + k];
          [[loom::unroll]] for (unsigned j = 0; j < 4; ++j) {
            gain_sums[r] += g[j] * x[j];
            forget_sums[r] += f[j] * x[j];
          }
        }
      }
      [[loom::unroll]] for (unsigned r = 0; r < 4; ++r) {
        unsigned row = row_panel * panel_rows + first_row + 4 * r;
        if (row < rows) {
          unsigned out_column = panel * panel_columns + column;
          unsigned offset = row * mixture_stride + out_column;
          output[row * channels + out_column] = blend(current[offset], message[offset], gain_sums[r], forget_sums[r]);
        }
      }
      kernel::workgroup::barrier();
    }
  }
}

// Each lane retains its original columns across the workgroup reduction.
// Both products use FP32, with a single BF16 rounding at publication.
[[loom::kernel(normalization_grid)]] void inkling_control_norm(const unsigned* epoch, const float* input, const float* weight, std::bfloat16_t* output) {
  constexpr unsigned columns_per_lane = channels / normalization_threads;
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    float values[columns_per_lane];
    float squares = 0.f;
    [[loom::unroll]] for (unsigned k = 0; k < columns_per_lane; ++k) {
      float value = input[row * channels + lane + k * normalization_threads];
      values[k] = value;
      squares += value * value;
    }
    float total = kernel::workgroup::reduce::addf(squares);
    float inverse = approximate::rsqrtf(total / float(channels) + 1.e-6f);
    [[loom::unroll]] for (unsigned k = 0; k < columns_per_lane; ++k) {
      unsigned column = k * normalization_threads + lane;
      output[row * channels + column] = std::bfloat16_t(values[k] * inverse * weight[column]);
    }
  }
}
