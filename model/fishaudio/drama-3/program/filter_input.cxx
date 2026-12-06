// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"

namespace k = loom::kernel;

// A filter consumes a chronological F16 window per voice. Each prefix worker
// owns the same ring cell for its last read and its next write.
extern "C" [[loom::kernel(fish::linear_grid)]] void fish_conv_pack(const float* input, const unsigned* members, _Float16* history, _Float16* packed, const unsigned* cohort, unsigned frames, unsigned width, unsigned retained, unsigned input_rate, unsigned slot_stride) {
  unsigned stride = frames + retained;
  unsigned count = cohort[0] * stride * width;
  unsigned first = k::workgroup::id.x * 64 + k::workitem::id.x;
  unsigned step = k::workgroup::count.x * 64;
  if (!retained) {
    for (unsigned i = first; i < count; i += step) packed[i] = static_cast<_Float16>(input[i]);
    return;
  }
  for (unsigned i = first; i < count; i += step) {
    unsigned row = i / width;
    unsigned frame = row % stride;
    unsigned member = row / stride;
    unsigned channel = i % width;
    if (frame >= retained) {
      packed[i] = static_cast<_Float16>(input[(member * frames + frame - retained) * width + channel]);
    } else {
      unsigned position = members[member * 2 + 1] * input_rate;
      unsigned lookback = retained - frame;
      bool valid = position >= lookback;
      unsigned slot = valid ? (position - lookback) % retained : position + frame;
      unsigned cell = members[member * 2] * slot_stride + slot * width + channel;
      packed[i] = valid ? history[cell] : static_cast<_Float16>(0);
      if (frame < frames) {
        // A chunk can wrap several times. Only its last sample for this slot
        // survives into the next chunk.
        unsigned last = frames - 1 - (frames - 1 - frame) % retained;
        history[cell] = static_cast<_Float16>(input[(member * frames + last) * width + channel]);
      }
    }
  }
}
