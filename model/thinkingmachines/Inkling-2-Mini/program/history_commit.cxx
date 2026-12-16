// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_history.h"

namespace kernel = loom::kernel;
namespace history = inkling::history;
using BFloat = std::bfloat16_t;
using Size = history::Size;
using Word64 = unsigned long long;

constexpr unsigned hidden_width = 2304;
constexpr unsigned projection_width = 8576;
constexpr unsigned query_width = 3072;
constexpr unsigned key_width = history::kv_heads * history::head_channels;
constexpr unsigned kv_width = 2 * key_width;
constexpr unsigned threads = 64;
constexpr unsigned tiles_per_row = hidden_width / threads;

static kernel::configuration commit_grid(unsigned rows, unsigned units) {
  unsigned tiles = rows * tiles_per_row;
  return {{tiles < units * 8 ? tiles : units * 8, 1, 1}, {threads, 1, 1}};
}

LOOM_INLINE static void publish_page(HistoryGeometry geometry, const Word64* origins, unsigned slot, unsigned visit,
                                     unsigned position, unsigned channel, const BFloat* staged, Size row, unsigned rows, BFloat* arena) {
  unsigned page = history::page_map(origins, slot)[position / history::page_positions];
  unsigned head = channel % key_width / history::head_channels;
  unsigned column = channel % history::head_channels, time = position % history::page_positions;
  Size base = history::page_word(geometry, page) + history::page_head(geometry, visit, head);
  BFloat value = staged[row * kv_width + channel];
  if (geometry.compact) {
    auto* plane = reinterpret_cast<history::CompactPageHead*>(arena + base);
    if (channel < key_width) {
      float scale = float(staged[Size(rows) * kv_width + row * history::kv_heads + head]);
      plane->keys[column / 16][time][column % 16] = static_cast<signed char>(float(value) / scale);
      if (!column) plane->key_scales[time] = std::float16_t(scale);
    } else {
      plane->values[column][time] = loom::convert<loom::type::float8_e4m3fn_t>(float(value) * history::value_gain);
    }
  } else {
    auto* plane = reinterpret_cast<history::BFloatPageHead*>(arena + base);
    if (channel < key_width) plane->keys[column / 16][time][column % 16] = value;
    else plane->values[column][time] = value;
  }
}

LOOM_INLINE static void publish_window(HistoryGeometry geometry, unsigned visit, unsigned position, unsigned end, unsigned channel,
                                       const BFloat* staged, Size row, const BFloat* reader, BFloat* writer, bool fork) {
  unsigned head = channel % key_width / history::head_channels;
  unsigned component = (channel / key_width) * history::head_channels + channel % history::head_channels;
  Size base = history::window_head(geometry, visit, head) + component;
  // A whole prompt can wrap the ring more than once in this dispatch. Only
  // the final occupant of each slot may write it.
  unsigned first_live = end > geometry.window_slots ? end - geometry.window_slots : 0;
  if (position >= first_live)
    writer[base + (position % geometry.window_slots) * (2 * history::head_channels)] = staged[row * kv_width + channel];
  if (fork) {
    unsigned oldest = position > 1023 ? position - 1023 : 0;
    for (unsigned prior = oldest > first_live ? oldest : first_live; prior < position; ++prior) {
      Size at = base + (prior % geometry.window_slots) * (2 * history::head_channels);
      writer[at] = reader[at];
    }
  }
}

// One visit owns a convolution ring containing projected K/V, the attention
// output, and the expert output. A four-tap convolution at the next position
// needs the current row and two predecessors from the parent of a new branch.
LOOM_INLINE static void publish_convolution(ConvolutionGeometry geometry, unsigned visit, unsigned position, unsigned end,
                                            unsigned channel, Size row, const BFloat* projection, const BFloat* attention,
                                            const BFloat* experts, const BFloat* reader, BFloat* writer, bool fork) {
  Size ring = Size(visit) * geometry.positions * geometry.channels;
  if (end - position <= geometry.positions) {
    BFloat* destination = writer + ring + (position % geometry.positions) * geometry.channels;
    if (channel < kv_width) destination[channel] = projection[row * projection_width + query_width + channel];
    destination[history::attention_field + channel] = attention[row * hidden_width + channel];
    destination[history::experts_field + channel] = experts[row * hidden_width + channel];
  }
  if (fork) {
    for (unsigned lag = 1; lag <= position && lag < 3 && end - position + lag <= geometry.positions; ++lag) {
      Size at = ring + ((position - lag) % geometry.positions) * geometry.channels + channel;
      if (channel < kv_width) writer[at] = reader[at];
      writer[at + history::attention_field] = reader[at + history::attention_field];
      writer[at + history::experts_field] = reader[at + history::experts_field];
    }
  }
}

[[loom::kernel(commit_grid)]] void inkling_state_commit(unsigned visit, const unsigned* epoch, const unsigned* coordinates,
                                                        const Word64* origins, const BFloat* projection, const BFloat* attention,
                                                        const BFloat* experts, const BFloat* key_value, BFloat* arena) {
  HistoryGeometry geometry = inkling_target_kv_geometry();
  ConvolutionGeometry convolution = inkling_target_convolution_geometry();
  unsigned lane = kernel::workitem::id.x;
  for (unsigned tile = kernel::workgroup::id.x; tile < epoch[0] * tiles_per_row; tile += unsigned(kernel::workgroup::count.x)) {
    unsigned row = tile / tiles_per_row, channel = tile % tiles_per_row * threads + lane;
    const unsigned* coordinate = coordinates + Size(row) * 4;
    unsigned slot = coordinate[0], position = coordinate[1], first = coordinate[2], end = coordinate[3];
    if (position >= end) continue;
    auto state = sequence::resident::binding(sequence::resident::row(origins, slot), position);
    const BFloat* reader = arena + Size(state.anchor) / sizeof(BFloat);
    BFloat* writer = arena + Size(state.writer) / sizeof(BFloat);
    bool fork = row == first && state.at_fork && state.anchor != state.writer;
    if (channel < kv_width) {
      if (visit % 6 == 5) publish_page(geometry, origins, slot, visit, position, channel, key_value, row, epoch[0], arena);
      else publish_window(geometry, visit, position, end, channel, key_value, row, reader, writer, fork);
    }
    publish_convolution(convolution, visit, position, end, channel, row, projection, attention, experts, reader, writer, fork);
  }
}
