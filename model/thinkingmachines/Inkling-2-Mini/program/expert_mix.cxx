// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert.h"
#include <loomcxx/kernel.h>
#include <loomcxx/template.h>
#include <stdfloat>

namespace kernel = loom::kernel;
using Index = loom::type::index;
using BFloat16 = std::bfloat16_t;

using inkling::expert::choices;
constexpr unsigned channels = inkling::expert::hidden;
LOOM_TEMPLATE_DECL("inkling.expert.gain_before_down") bool gain_before_down();
constexpr unsigned tile_width = 64;
constexpr unsigned tiles_per_row = channels / tile_width;
static_assert(channels % tile_width == 0);

static kernel::configuration channel_tiles(Index rows, unsigned compute_units) {
  unsigned row_count = static_cast<long long>(rows);
  unsigned tiles = row_count * tiles_per_row;
  unsigned resident = compute_units * 8;
  return {{tiles < resident ? tiles : resident, 1, 1}, {tile_width, 1, 1}};
}

// Down projections are in the router's original [token, choice, channel]
// order. Each lane reduces the eight choices for its own output channel.
[[loom::kernel(channel_tiles)]] void inkling_expert_mix(const unsigned* epoch, const BFloat16* projected, const float* gains, BFloat16* output) {
  bool preweighted = gain_before_down();
  unsigned tile_count = epoch[0] * tiles_per_row;
  unsigned lane = kernel::workitem::id.x;
  for (unsigned tile = kernel::workgroup::id.x; tile < tile_count; tile += unsigned(kernel::workgroup::count.x)) {
    decltype(sizeof(0)) row = tile / tiles_per_row;
    unsigned channel = (tile % tiles_per_row) * tile_width + lane;
    float sum = 0.0f;
    [[loom::unroll]] for (unsigned choice = 0; choice < choices; ++choice) {
      auto assignment = row * choices + choice;
      float value = float(projected[assignment * channels + channel]);
      sum += preweighted ? value : value * gains[assignment];
    }
    output[row * channels + channel] = BFloat16(sum);
  }
}
