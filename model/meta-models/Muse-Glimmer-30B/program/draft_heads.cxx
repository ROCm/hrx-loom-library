// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <stdfloat>
#include "motif/tensor/head_pair.h"

namespace kernel = loom::kernel;
using Half = std::float16_t;
using Pair = attention::Pair;
using Size = __SIZE_TYPE__;

namespace {
// DFlash2 pairs channels 0 and 64. The target pairs 0 and 1. Both use
// the same phase at a given frequency and absolute sequence position.
LOOM_INLINE static Pair rotated(const float* head, const float* gain, Pair phase) {
  unsigned lane = kernel::workitem::id.x;
  float left = head[lane], right = head[lane + 64];
  float inverse = normalization::rms_inverse_pair(left, right, 1.f / 128.f, 1.e-5f);
  return attention::rotate_pair(left * inverse * gain[lane], right * inverse * gain[lane + 64], phase[0], phase[1]);
}

static kernel::configuration key_grid(unsigned rows) { return {{rows, 8, 1}, {64, 1, 1}}; }
static kernel::configuration query_grid(unsigned rows) { return {{rows, 32, 1}, {64, 1, 1}}; }
}  // namespace

// Target-produced context maps each row through the resident's page table.
// Private proposal K/V instead supplies the dense row offset. Both layouts
// keep one plane per key/value and store the complete unrotated value head.
[[loom::kernel(key_grid)]] void muse_dflash_store_kv(unsigned slots, unsigned plane, const unsigned* destinations, const Pair* phases, const float* keys, const float* values, const float* gain, Half* cache) {
  Size row = kernel::workgroup::id.x, head = kernel::workgroup::id.y, lane = kernel::workitem::id.x;
  Size input = (row * 8 + head) * 128;
  Size plane_words = Size(slots) * 1024;
  Size key = Size(plane) * plane_words + (Size(destinations[row]) * 8 + head) * 128;
  Pair pair = rotated(keys + input, gain, phases[row * 64 + lane]);
  cache[key + lane] = static_cast<Half>(pair[0]);
  cache[key + lane + 64] = static_cast<Half>(pair[1]);
  cache[key + plane_words + lane] = static_cast<Half>(values[input + lane]);
  cache[key + plane_words + lane + 64] = static_cast<Half>(values[input + lane + 64]);
}

[[loom::kernel(query_grid)]] void muse_dflash_rotate_queries(const Pair* phases, const float* queries, const float* gain, float* prepared) {
  Size row = kernel::workgroup::id.x, head = kernel::workgroup::id.y, lane = kernel::workitem::id.x;
  Size first = (row * 32 + head) * 128;
  Pair pair = rotated(queries + first, gain, phases[row * 64 + lane]);
  prepared[first + lane] = pair[0];
  prepared[first + lane + 64] = pair[1];
}
