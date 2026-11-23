// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "attention_history.h"

namespace inkling::attention {

// One epoch owns this result. Every visit reads the same physical page map.
struct SharedHistory {
  // Consecutive 16-token pages visible at the same physical address to all spans.
  unsigned pages;
  // Prefix reductions shared between verification rows. Other reductions stay private.
  unsigned verification_shards;
  // Request-local groups of up to 16 prompt queries that share those pages.
  unsigned prompt_bands;
};

constexpr unsigned page_tokens = history::page_positions;
constexpr unsigned prefix_threshold = 2048;
constexpr unsigned bias_window = 1024;

LOOM_INLINE static bool can_share(unsigned spans, unsigned longest) { return spans > 1 && longest >= 32768; }

LOOM_INLINE static bool use_prompt_tiles(unsigned rows, unsigned spans) { return rows >= 16 && rows >= 8 * spans; }

// The prompt kernel owns the remaining keys, including its learned position bias.
LOOM_INLINE static unsigned complete_prefix(unsigned start, unsigned position) {
  if (position < prefix_threshold) return 0;
  unsigned end = position + 1 - bias_window;
  return (start < end ? start : end) & ~31u;
}

}  // namespace inkling::attention
