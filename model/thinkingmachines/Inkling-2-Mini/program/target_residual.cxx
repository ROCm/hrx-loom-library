// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_history.h"
#include "depth.h"
#include "epoch.h"

namespace kernel = loom::kernel;
namespace history = inkling::history;
namespace depth = inkling::depth;
using BFloat = std::bfloat16_t;
using Size = __SIZE_TYPE__;

constexpr unsigned threads = 64;
constexpr unsigned tiles_per_row = depth::channels / threads;

static kernel::configuration residual_grid(unsigned rows, unsigned compute_units) {
  unsigned tiles = rows * tiles_per_row;
  unsigned budget = 8 * compute_units;
  return {{tiles < budget ? tiles : budget, 1, 1}, {threads, 1, 1}};
}

// Each workgroup filters adjacent channels. The offset selects the field
// written by this visit's history commit; the endpoint selects the session
// state inherited by this span.
template <unsigned Field, typename Base, typename Output>
LOOM_INLINE static void add_residual(bool restart, unsigned visit, const inkling::Epoch* epoch, const inkling::Coordinate* coordinates, const BFloat* staged, const BFloat* arena, const unsigned long long* origins, const float* taps, const Base* base, Output* output) {
  auto geometry = inkling_target_convolution_geometry();
  unsigned lane = kernel::workitem::id.x;
  for (unsigned tile = kernel::workgroup::id.x; tile < epoch->rows * tiles_per_row; tile += unsigned(kernel::workgroup::count.x)) {
    unsigned row = tile / tiles_per_row;
    unsigned channel = (tile % tiles_per_row) * threads + lane;
    const auto& coordinate = coordinates[row];
    Size endpoint = history::readable_endpoint(origins, coordinate.resident, coordinate.start_position(row));
    const BFloat* ring = arena + endpoint + Size(visit) * geometry.positions * geometry.channels + Field;
    float filtered = history::convolve<depth::channels>(staged, ring, geometry, taps, nullptr, coordinate.position, row, coordinate.first_token, channel, false);
    unsigned offset = row * depth::channels + channel;
    output[offset] = Output(restart ? filtered : filtered + float(base[offset]));
  }
}

// Attention starts a fresh residual at a block boundary. The experts always
// add to that FP32 residual and publish a BF16 state for the following visit.
[[loom::kernel(residual_grid)]] void inkling_depth_post(bool boundary, unsigned visit, const inkling::Epoch* epoch, const inkling::Coordinate* coordinates, const BFloat* hidden, const BFloat* attention, const BFloat* arena, const unsigned long long* origins, const float* taps, float* residual) {
  add_residual<history::attention_field>(boundary, visit, epoch, coordinates, attention, arena, origins, taps, hidden, residual);
}

[[loom::kernel(residual_grid)]] void inkling_depth_finish(unsigned visit, const inkling::Epoch* epoch, const inkling::Coordinate* coordinates, const BFloat* experts, const BFloat* arena, const unsigned long long* origins, const float* taps, const float* residual, BFloat* output) {
  add_residual<history::experts_field>(false, visit, epoch, coordinates, experts, arena, origins, taps, residual, output);
}
