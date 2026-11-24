// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <stdfloat>

struct ConvolutionGeometry {
  // Positions in each visit's ring, including the tentative successors.
  unsigned positions;
  // BF16 projected features stored for each position.
  unsigned channels;
};

ConvolutionGeometry inkling_target_convolution_geometry();

struct HistoryGeometry {
  // Total 16-bit words in a shared page divided by its position count.
  unsigned page_stride;
  // BF16 offset of the first target sliding window in a writable endpoint.
  unsigned window_origin;
  // Positions retained per head, including tentative draft tokens.
  unsigned window_slots;
};

HistoryGeometry inkling_target_kv_geometry();

namespace inkling::history {

using Size = __SIZE_TYPE__;

constexpr unsigned page_positions = 16;
constexpr unsigned head_channels = 128;
constexpr unsigned kv_heads = 8;
constexpr float value_gain = 32.f;

[[loom::config("inkling.attention.history.compact")]] extern const bool compact;

struct CompactPageHead {
  // A matrix row reads sixteen signed key channels from one position.
  signed char keys[head_channels / 16][page_positions][16];
  // A matrix column reads the same value channel across sixteen positions.
  loom::type::float8_e4m3fn_t values[head_channels][page_positions];
  // Power-of-two multiplier for all key channels at each position.
  std::float16_t key_scales[page_positions];
};

struct BFloatPageHead {
  // Sixteen consecutive key channels at a single position form a matrix row.
  std::bfloat16_t keys[head_channels / 16][page_positions][16];
  // Sixteen consecutive positions of a value channel form a matrix column.
  std::bfloat16_t values[head_channels][page_positions];
};

LOOM_INLINE static const unsigned* page_map(const unsigned long long* origins, unsigned slot) {
  return reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(origins) + Size(origins[Size(slot) * 5 + 4]));
}

LOOM_INLINE static Size page_word(HistoryGeometry geometry, unsigned page) {
  return Size(page) * page_positions * geometry.page_stride;
}

// The page starts with one equally sized plane per target visit and K/V
// head. The drafter owns the final sixteen rows of BF16 keys and values.
LOOM_INLINE static Size page_head(HistoryGeometry geometry, unsigned visit, unsigned head) {
  constexpr unsigned full_visits = 8;
  constexpr unsigned draft_words_per_position = 2 * kv_heads * head_channels;
  unsigned target_words = page_positions * (geometry.page_stride - draft_words_per_position);
  unsigned plane = visit / 6 * kv_heads + head;
  return Size(plane) * (target_words / (full_visits * kv_heads));
}

// A private endpoint holds one ring per sliding visit and K/V head.
LOOM_INLINE static Size window_head(HistoryGeometry geometry, unsigned visit, unsigned head) {
  unsigned sliding_visit = visit - visit / 6;
  return geometry.window_origin + Size(sliding_visit * kv_heads + head) * geometry.window_slots * (2 * head_channels);
}

// The plan identifies the committed endpoint by its start position. A span
// continuing a tentative branch reads the other endpoint. Origins are bytes.
LOOM_INLINE static Size readable_endpoint(const unsigned long long* origins, unsigned slot, unsigned start) {
  const auto* record = origins + Size(slot) * 5;
  return Size(record[start != record[3]]) / sizeof(std::bfloat16_t);
}

}  // namespace inkling::history
