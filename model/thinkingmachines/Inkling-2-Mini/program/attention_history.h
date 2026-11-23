// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <stdfloat>

struct ConvolutionGeometry {
  // Positions in each visit's ring, including the tentative successors.
  unsigned positions;
  // BF16 projected features stored for each position.
  unsigned channels;
};

ConvolutionGeometry inkling_target_convolution_geometry();

struct HistoryGeometry {
  // BF16 words per token across the eight full target visits and the draft.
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

LOOM_INLINE static const unsigned* page_map(const unsigned long long* origins, unsigned slot) {
  return reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(origins) + Size(origins[Size(slot) * 5 + 4]));
}

LOOM_INLINE static Size page_word(HistoryGeometry geometry, unsigned page) {
  return Size(page) * page_positions * geometry.page_stride;
}

// Four full-attention head planes occupy each token's target portion. The
// last words at that stride belong to the full-attention draft layer.
LOOM_INLINE static Size page_head(HistoryGeometry geometry, unsigned visit, unsigned head) {
  unsigned plane = visit / 6 * kv_heads + head;
  return Size(plane / 4) * geometry.page_stride + (plane % 4) * page_positions * (2 * head_channels);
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
