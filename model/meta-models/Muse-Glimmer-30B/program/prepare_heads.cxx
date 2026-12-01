// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/numeric.h>
#include <stdfloat>

#include "motif/tensor/head_pair.h"

namespace kernel = loom::kernel;
using Float4 = float __attribute__((ext_vector_type(4)));
using Half4 = std::float16_t __attribute__((ext_vector_type(4)));
using Size = __SIZE_TYPE__;

constexpr unsigned lanes = 32, head_width = 128, query_heads = 32, kv_heads = 2;
constexpr unsigned heads_per_group = 8;

using RowCount = loom::type::view<loom::type::shape<1>, const unsigned>;

static kernel::configuration head_grid(RowCount live) {
  return {{loom::view::load(live, 0), 1, 1}, {heads_per_group * lanes, 1, 1}};
}

// One group of 32 lanes covers a head. A packet holds two adjacent rotary
// pairs. The learned gain includes the checkpoint's query scaling factor.
LOOM_INLINE static Float4 prepare_head(Float4 input, Float4 weight, bool rotary, Float4 phase) {
  Float4 sq = input * input;
  float sum = kernel::subgroup::reduce::addf<lanes>(sq[0] + sq[1] + sq[2] + sq[3]);
  Float4 value = (input * loom::scalar::approximate::rsqrtf(sum / float(head_width) + 1.e-5f)) * weight;
  if (rotary) {
    auto a = attention::rotate_pair(value[0], value[1], phase[0], phase[1]);
    auto b = attention::rotate_pair(value[2], value[3], phase[2], phase[3]);
    value = Float4{a[0], a[1], b[0], b[1]};
  }
  return value;
}

// One workgroup consumes a token. All layers reuse its phase table and slot
// directory. The layer binding starts at its K plane, followed by its V plane.
[[loom::kernel(head_grid)]] void muse_prepare_heads(bool rotary, unsigned slots, const unsigned* destinations, const Float4* phases, const Float4* query_gain, const Float4* key_gain, const Float4* queries, const Float4* keys, const Float4* values, Float4* prepared, Half4* cache) {
  unsigned row = kernel::workgroup::id.x;
  unsigned worker = kernel::workitem::id.x;
  unsigned lane = worker % lanes, head = worker / lanes;
  Float4 phase{};
  if (rotary) phase = phases[Size(row) * lanes + lane];
  [[loom::unroll]] for (unsigned first = 0; first < query_heads; first += heads_per_group) {
    Size packet = (Size(row) * query_heads + first + head) * lanes + lane;
    prepared[packet] = prepare_head(queries[packet], query_gain[lane], rotary, phase);
  }
  if (head < kv_heads) {
    Size source = (Size(row) * kv_heads + head) * lanes + lane;
    Size target = (Size(destinations[row]) * kv_heads + head) * lanes + lane;
    cache[target] = loom::convert<Half4>(prepare_head(keys[source], key_gain[lane], rotary, phase));
    cache[Size(slots) * kv_heads * lanes + target] = loom::convert<Half4>(values[source]);
  }
}
