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

// The plan identifies the committed endpoint by its start position. A span
// continuing a tentative branch reads the other endpoint. Origins are bytes.
LOOM_INLINE static Size readable_endpoint(const unsigned long long* origins, unsigned slot, unsigned start) {
  const auto* record = origins + Size(slot) * 5;
  return Size(record[start != record[3]]) / sizeof(std::bfloat16_t);
}

}  // namespace inkling::history
