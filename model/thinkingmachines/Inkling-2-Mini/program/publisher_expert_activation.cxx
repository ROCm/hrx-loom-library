// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert.h"
#include "motif/format/block_scaled/activation.h"
#include <stdfloat>

namespace kernel = loom::kernel;
using BFloat = std::bfloat16_t;
using Size = __SIZE_TYPE__;
namespace expert = inkling::expert;

namespace {
constexpr unsigned pack_threads = 256;
constexpr unsigned round_threads = 128;

template <unsigned GroupsPerToken, unsigned Threads>
static kernel::configuration grid(unsigned tokens, unsigned compute_units) {
  unsigned groups = tokens * GroupsPerToken;
  unsigned resident = 8 * compute_units;
  return {{groups < resident ? groups : resident, 1, 1}, {Threads, 1, 1}};
}

// A group owns one complete row, including its peak. Groups stride over
// all routed choices when the packet exceeds the resident grid.
template <unsigned Width, unsigned RowsPerToken>
LOOM_INLINE static void pack_rows(const unsigned* epoch, const BFloat* input, unsigned* output) {
  constexpr unsigned words = expert::publisher::packed_row_words(Width);
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0] * RowsPerToken; row += unsigned(kernel::workgroup::count.x)) {
    const BFloat* values = input + Size(row) * Width;
    unsigned* packed = output + Size(row) * words;
    float peak = 0;
    for (unsigned column = lane; column < Width; column += pack_threads) {
      peak = loom::scalar::maxnumf(peak, loom::scalar::absf(float(values[column])));
    }
    peak = kernel::workgroup::reduce::maxnumf(peak);
    auto scale = block_scaled::nvfp4::row_scale(peak, expert::publisher::activation_range);
    if (lane == 0) packed[0] = __builtin_bit_cast(unsigned, peak);
    for (unsigned column = lane; column < Width; column += pack_threads) {
      auto code = block_scaled::nvfp4::encode_four_six(float(values[column]), scale);
      unsigned word = kernel::subgroup::reduce::ori<8>(code.nibble << (4 * (column & 7)));
      unsigned block = 1 + 3 * (column / 16);
      if ((column & 7) == 0) packed[block + ((column >> 3) & 1)] = word;
      if ((column & 15) == 0) packed[block + 2] = code.scale;
    }
  }
}

// Consecutive 32-lane partitions each round one MX block. All partitions
// remain independent on targets with larger native subgroups.
template <unsigned GroupsPerToken>
LOOM_INLINE static void round_blocks(const unsigned* epoch, const BFloat* input, BFloat* output) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned group = kernel::workgroup::id.x; group < epoch[0] * GroupsPerToken; group += unsigned(kernel::workgroup::count.x)) {
    Size channel = Size(group) * round_threads + lane;
    output[channel] = block_scaled::round_mxfp8(input[channel]);
  }
}
constexpr unsigned hidden_groups = expert::hidden / round_threads;
constexpr unsigned middle_groups = expert::choices * (expert::intermediate / round_threads);
}  // namespace

[[loom::kernel(grid<1, pack_threads>)]] void inkling_publisher_nvfp4_pack_hidden(const unsigned* epoch, const BFloat* input, unsigned* output) {
  pack_rows<expert::hidden, 1>(epoch, input, output);
}

[[loom::kernel(grid<expert::choices, pack_threads>)]] void inkling_publisher_nvfp4_pack_middle(const unsigned* epoch, const BFloat* input, unsigned* output) {
  pack_rows<expert::intermediate, expert::choices>(epoch, input, output);
}

[[loom::kernel(grid<hidden_groups, round_threads>)]] void inkling_publisher_mxfp8_round_hidden(const unsigned* epoch, const BFloat* input, BFloat* output) {
  round_blocks<hidden_groups>(epoch, input, output);
}

[[loom::kernel(grid<middle_groups, round_threads>)]] void inkling_publisher_mxfp8_round_middle(const unsigned* epoch, const BFloat* input, BFloat* output) {
  round_blocks<middle_groups>(epoch, input, output);
}
