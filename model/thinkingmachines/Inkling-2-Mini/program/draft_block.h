// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <stdfloat>

namespace inkling::draft {

using BFloat = std::bfloat16_t;
using Index = loom::type::index;
using Size = __SIZE_TYPE__;
using Word64 = unsigned long long;
using Phase = float __attribute__((ext_vector_type(2)));

constexpr unsigned block_rows = 8;  // One accepted anchor and seven masks.
constexpr unsigned hidden_width = 2304;
constexpr unsigned feed_width = 9216;
constexpr unsigned query_heads = 24;
constexpr unsigned kv_heads = 8;
constexpr unsigned queries_per_key = query_heads / kv_heads;
constexpr unsigned head_width = 128;
constexpr unsigned half_head = head_width / 2;
constexpr unsigned kv_width = kv_heads * head_width;
constexpr unsigned page_tokens = 16;
constexpr unsigned sliding_window = 1024;
// A rejected seven-token proposal must leave the entire committed window readable.
constexpr unsigned history_slots = sliding_window + block_rows - 1;

// Each physical page ends with sixteen dense draft rows. Positions within
// that field are one draft K/V row apart for every target history format.
LOOM_INLINE static Size paged_key_word(unsigned token, unsigned field, unsigned stride, unsigned head) {
  Size page = Size(token / page_tokens) * page_tokens * stride;
  return page + field + (token % page_tokens) * (2 * kv_width) + head * head_width;
}

// Sliding fields are head-major inside an endpoint, with adjacent K/V.
LOOM_INLINE static Size sliding_key_word(unsigned position, unsigned field, unsigned stride, unsigned head) {
  return field + (Size(head) * history_slots + position % history_slots) * stride;
}

LOOM_INLINE static unsigned resident_groups(unsigned work, unsigned compute_units) {
  unsigned capacity = 8 * compute_units;
  return work < capacity ? work : capacity;
}

template <unsigned groups_per_row, unsigned threads>
static loom::kernel::configuration row_grid(Index live_rows, unsigned compute_units) {
  unsigned work = unsigned(static_cast<long long>(live_rows)) * groups_per_row;
  return {{resident_groups(work, compute_units), 1, 1}, {threads, 1, 1}};
}

}  // namespace inkling::draft
