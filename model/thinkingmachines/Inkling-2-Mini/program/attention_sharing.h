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

// One shard of a single query head. The numerator and mass are scaled
// relative to the peak so they can be rescaled together at reduction.
struct Partial {
  // Unnormalized weighted value for each output channel.
  float values[history::head_channels];
  // Largest attention score in this shard, including its sink if present.
  float peak;
  // Sum of the exponential weights relative to the peak.
  float mass;
};

constexpr unsigned page_tokens = history::page_positions;
constexpr unsigned prefix_threshold = 2048;
constexpr unsigned bias_window = 1024;

LOOM_INLINE static bool can_share(unsigned spans, unsigned longest) { return spans > 1 && longest >= 32768; }

LOOM_INLINE static bool use_prompt_tiles(unsigned rows, unsigned spans) { return rows >= 16 && rows >= 8 * spans; }

LOOM_INLINE static bool use_matrix_verification(unsigned rows, unsigned spans, unsigned longest) {
  return rows && !use_prompt_tiles(rows, spans) && longest >= 4096 && (rows >= 4 * spans || longest >= 32768);
}

// Split long histories for parallel attention. Wider packets already expose
// parallel work across rows and share the same pool of partial reductions.
LOOM_INLINE static unsigned history_shards(unsigned rows, unsigned length) {
  unsigned pages = (length + page_tokens - 1) / page_tokens;
  unsigned limit = 16;
  if (rows > 128) {
    unsigned available = 2048 / rows;
    limit = available > 2 ? available : 2;
  }
  return pages < limit ? pages : limit;
}

LOOM_INLINE static unsigned verification_shards(unsigned rows, unsigned longest) {
  if (longest >= 32768 && rows <= 16) return rows <= 8 ? 64 : 32;
  return history_shards(rows, longest);
}

// The prompt kernel owns the remaining keys, including its learned position bias.
LOOM_INLINE static unsigned complete_prefix(unsigned start, unsigned position) {
  if (position < prefix_threshold) return 0;
  unsigned end = position + 1 - bias_window;
  return (start < end ? start : end) & ~31u;
}

}  // namespace inkling::attention
