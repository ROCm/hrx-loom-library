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
  // Full target pages store signed byte keys and E4M3FN values in compact mode.
  bool compact;
};

HistoryGeometry inkling_target_kv_geometry();

namespace inkling::history {

using Size = __SIZE_TYPE__;

constexpr unsigned page_positions = 16;
constexpr unsigned head_channels = 128;
constexpr unsigned kv_heads = 8;
constexpr float value_gain = 32.f;
// A convolution ring position stores projected K/V, attention output, then expert output.
constexpr unsigned attention_field = 2 * kv_heads * head_channels;
constexpr unsigned experts_field = attention_field + 2304;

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

// The first few tokens of a span may read taps from the committed ring.
// Once a tap falls inside the span, its value is in the staged projection.
// Both pointers start at the first channel of the caller's field. At the
// maximum 2^20 rows, residual element indices fit in unsigned. The wider
// K/V projection uses a size_t row to cover its full address range.
template <unsigned StagedPitch, typename RowIndex>
LOOM_INLINE static float convolve(const std::bfloat16_t* staged, const std::bfloat16_t* ring, ConvolutionGeometry geometry, const float* weights, const std::bfloat16_t* extra, unsigned position, RowIndex row, unsigned first, unsigned channel, bool dynamic_weights) {
  float sum = float(staged[row * StagedPitch + channel]);
  [[loom::unroll]] for (unsigned lag = 0; lag < 4; ++lag) {
    if (lag <= position) {
      float past = lag <= row - first ? float(staged[(row - lag) * StagedPitch + channel])
                                      : float(ring[((position - lag) % geometry.positions) * geometry.channels + channel]);
      float weight = weights[channel * 4 + 3 - lag];
      if (dynamic_weights) weight += float(extra[lag]);
      sum += past * weight;
    }
  }
  return float(std::bfloat16_t(sum * (dynamic_weights ? 1.f / 3.f : 0.4472135955f)));
}

}  // namespace inkling::history
