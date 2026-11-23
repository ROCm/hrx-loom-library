// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "draft_block.h"

#include <loomcxx/math.h>
#include <loomcxx/target.h>

using namespace inkling::draft;
namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;

using Epoch = loom::type::buffer<const unsigned>;
using HistoryPacket = BFloat __attribute__((ext_vector_type(4), aligned(2)));
constexpr unsigned packet_elements = sizeof(HistoryPacket) / sizeof(BFloat);
constexpr unsigned position_end_word = 1;
constexpr unsigned draft_owners_word = 4;
constexpr unsigned owner_shard_capacity = 64;
constexpr unsigned partial_words = head_width + 2;  // Value sums, peak, and mass.

LOOM_INLINE loom::type::offset inkling_draft_partial_bytes() {
  return loom::type::offset{owner_shard_capacity * block_rows * query_heads * partial_words * sizeof(float)};
}

LOOM_INLINE static void copy_history_packet(BFloat* destination, const BFloat* source) {
  *reinterpret_cast<HistoryPacket*>(destination) = *reinterpret_cast<const HistoryPacket*>(source);
}

// Short windows and cohorts that fill the grid write directly to the output.
// Other owners divide the shared partial buffer among their long histories.
LOOM_INLINE static unsigned history_shards(unsigned owners, unsigned position_end, unsigned window) {
  unsigned history = position_end < window ? position_end : window;
  if (history <= 1024 || owners == 0 || owners >= owner_shard_capacity) return 1;
  unsigned tiles = 1 + (history - 1) / 1024;
  unsigned per_owner = owner_shard_capacity / owners;
  return tiles < per_owner ? tiles : per_owner;
}

static kernel::configuration attention_grid(Epoch epoch, unsigned window, unsigned compute_units) {
  auto header = loom::buffer::view<5>(epoch, {});
  unsigned owners = loom::view::load(header, draft_owners_word);
  unsigned shards = history_shards(owners, loom::view::load(header, position_end_word), window);
  return {{resident_groups(owners * kv_heads * shards, compute_units), 1, 1},
          {block_rows * loom::target::subgroup::size(), 1, 1}};
}

static kernel::configuration merge_grid(Epoch epoch, unsigned window, unsigned compute_units) {
  auto header = loom::buffer::view<5>(epoch, {});
  unsigned owners = loom::view::load(header, draft_owners_word);
  unsigned shards = history_shards(owners, loom::view::load(header, position_end_word), window);
  unsigned work = shards > 1 ? owners * block_rows * query_heads : 0;
  return {{resident_groups(work, compute_units), 1, 1}, {half_head, 1, 1}};
}

LOOM_INLINE static unsigned active_shards(unsigned history, unsigned capacity) {
  unsigned shards = (history + block_rows + 127) / 128;
  return shards < capacity ? shards : capacity;
}

// One subgroup owns one of the eight tentative positions and all three query
// heads that use this KV head. The eight subgroups share every fetched KV tile.
// The first half of lengths contains prefix lengths in compact owner order.
// Its second half maps each owner to its resident session's page table.
[[loom::kernel(attention_grid)]] void inkling_draft_attend(const unsigned* epoch, unsigned window, bool paged, unsigned field, unsigned stride, const unsigned* lengths, const Word64* origins, const BFloat* cache, const BFloat* query, const BFloat* key, const BFloat* block_kv, float* partial, BFloat* output) {
  constexpr unsigned columns_per_lane = 4;
  BFloat* tile = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(2 * block_rows * head_width);
  unsigned lane = kernel::subgroup::lane_id();
  unsigned subgroup = kernel::subgroup::id();
  unsigned width = kernel::subgroup::size();
  unsigned thread = kernel::workitem::id.x;
  unsigned owners = epoch[draft_owners_word];
  unsigned shards = history_shards(owners, epoch[position_end_word], window);
  for (unsigned work = kernel::workgroup::id.x; work < owners * kv_heads * shards; work += unsigned(kernel::workgroup::count.x)) {
    unsigned shard = work % shards;
    unsigned head = (work / shards) % kv_heads;
    unsigned owner = work / (shards * kv_heads);
    unsigned length = lengths[owner];
    unsigned history = length < window ? length : window;
    unsigned count = active_shards(history, shards);
    if (shard >= count) continue;
    // Split the prefix without multiplying its length by a shard index.
    unsigned positions = history + block_rows;
    unsigned per_shard = positions / count;
    unsigned remainder = positions % count;
    unsigned begin = shard * per_shard + (shard < remainder ? shard : remainder);
    unsigned end = begin + per_shard + unsigned(shard < remainder);
    unsigned resident = lengths[owners + owner];
    const Word64* origin = origins + Size(resident) * 5;
    Size source = paged ? Size(origin[4]) / sizeof(unsigned)
                        : Size(origin[unsigned(Word64(length) != origin[3])]) / sizeof(BFloat);
    unsigned value = paged ? kv_width : head_width;
    Size first_query = Size(owner * block_rows + subgroup) * query_heads + head * queries_per_key;

    float queries[queries_per_key][columns_per_lane];
    [[loom::unroll]] for (unsigned h = 0; h < queries_per_key; ++h) {
      [[loom::unroll]] for (unsigned i = 0; i < columns_per_lane; ++i) {
        unsigned column = lane + i * width;
        queries[h][i] = column < head_width ? float(query[(first_query + h) * head_width + column]) : 0.f;
      }
    }

    // A wave32 or wave64 carries the complete value head in registers. On
    // narrower subgroups each stripe computes the full dot and owns its slice
    // of the output. No partial normalization crosses workgroups.
    for (unsigned stripe = 0; stripe < head_width; stripe += columns_per_lane * width) {
      float sums[queries_per_key][columns_per_lane]{};
      float peaks[queries_per_key] = {-1.e30f, -1.e30f, -1.e30f};
      float denominators[queries_per_key]{};
      for (unsigned first = begin; first < end; first += block_rows) {
        unsigned used = end - first < block_rows ? end - first : block_rows;
        // A packet stays within one head, including the last partially filled tile.
        constexpr unsigned packets_per_head = head_width / packet_elements;
        for (unsigned packet = thread; packet < used * packets_per_head; packet += width * block_rows) {
          unsigned i = packet * packet_elements;
          unsigned position = first + i / head_width;
          unsigned column = head * head_width + i % head_width;
          if (position < history) {
            unsigned logical = length - history + position;
            Size at;
            if (paged) {
              const unsigned* pages = reinterpret_cast<const unsigned*>(origins) + source;
              unsigned physical = pages[logical / page_tokens] * page_tokens + logical % page_tokens;
              at = paged_key_word(physical, field, stride, head);
            } else {
              at = source + sliding_key_word(logical, field, stride, head);
            }
            at += i % head_width;
            copy_history_packet(tile + i, cache + at);
            copy_history_packet(tile + block_rows * head_width + i, cache + at + value);
          } else {
            unsigned row = owner * block_rows + position - history;
            copy_history_packet(tile + i, key + Size(row) * kv_width + column);
            copy_history_packet(tile + block_rows * head_width + i, block_kv + Size(row) * (2 * kv_width) + kv_width + column);
          }
        }
        kernel::workgroup::barrier();
        for (unsigned token = 0; token < used; ++token) {
          const BFloat* tile_key = tile + token * head_width;
          const BFloat* tile_value = tile_key + block_rows * head_width;
          float keys[columns_per_lane], values[columns_per_lane];
          [[loom::unroll]] for (unsigned i = 0; i < columns_per_lane; ++i) {
            unsigned column = lane + i * width;
            keys[i] = column < head_width ? float(tile_key[column]) : 0.f;
            values[i] = stripe + column < head_width ? float(tile_value[stripe + column]) : 0.f;
          }
          [[loom::unroll]] for (unsigned h = 0; h < queries_per_key; ++h) {
            float dot = 0.f;
            [[loom::unroll]] for (unsigned i = 0; i < columns_per_lane; ++i) dot += queries[h][i] * keys[i];
            for (unsigned column = lane + columns_per_lane * width; column < head_width; column += width) {
              dot += float(query[(first_query + h) * head_width + column]) * float(tile_key[column]);
            }
            float score = kernel::subgroup::reduce::addf(dot) * 0.08838834764831844f;
            float peak = loom::scalar::maxnumf(score, peaks[h]);
            float prior = approximate::expf(peaks[h] - peak);
            float weight = approximate::expf(score - peak);
            denominators[h] = denominators[h] * prior + weight;
            peaks[h] = peak;
            [[loom::unroll]] for (unsigned i = 0; i < columns_per_lane; ++i) {
              sums[h][i] = sums[h][i] * prior + weight * values[i];
            }
          }
        }
        kernel::workgroup::barrier();
      }
      [[loom::unroll]] for (unsigned h = 0; h < queries_per_key; ++h) {
        Size row = first_query + h;
        Size base = (row * shards + shard) * partial_words;
        [[loom::unroll]] for (unsigned i = 0; i < columns_per_lane; ++i) {
          unsigned column = stripe + lane + i * width;
          if (column < head_width) {
            if (shards == 1) output[row * head_width + column] = BFloat(sums[h][i] / denominators[h]);
            else partial[base + column] = sums[h][i];
          }
        }
        if (shards > 1 && lane == 0 && stripe == 0) {
          partial[base + head_width] = peaks[h];
          partial[base + head_width + 1] = denominators[h];
        }
      }
    }
  }
}

[[loom::kernel(merge_grid)]] void inkling_draft_merge(const unsigned* epoch, unsigned window, const unsigned* lengths, const float* partial, BFloat* output) {
  unsigned component = kernel::workitem::id.x;
  unsigned owners = epoch[draft_owners_word];
  unsigned shards = history_shards(owners, epoch[position_end_word], window);
  for (unsigned row = kernel::workgroup::id.x; row < owners * block_rows * query_heads; row += unsigned(kernel::workgroup::count.x)) {
    unsigned length = lengths[row / (block_rows * query_heads)];
    unsigned count = active_shards(length < window ? length : window, shards);
    const float* records = partial + Size(row) * shards * partial_words;
    float peak = -1.e30f;
    for (unsigned shard = 0; shard < count; ++shard) {
      peak = loom::scalar::maxnumf(peak, records[shard * partial_words + head_width]);
    }
    float left = 0.f, right = 0.f, denominator = 0.f;
    for (unsigned shard = 0; shard < count; ++shard) {
      const float* record = records + shard * partial_words;
      float weight = approximate::expf(record[head_width] - peak);
      left += weight * record[component];
      right += weight * record[component + half_head];
      denominator += weight * record[head_width + 1];
    }
    output[Size(row) * head_width + component] = BFloat(left / denominator);
    output[Size(row) * head_width + component + half_head] = BFloat(right / denominator);
  }
}
