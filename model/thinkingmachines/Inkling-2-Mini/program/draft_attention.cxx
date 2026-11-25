// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "draft_block.h"
#include "motif/tensor/matrix_wmma.h"

#include <loomcxx/math.h>
#include <loomcxx/numeric.h>
#include <loomcxx/target.h>

using namespace inkling::draft;
namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
namespace matrix = tensor::matrix::wave32;
using matrix::Accumulator;
using Operand = matrix::BFloat16x16;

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

[[loom::inline]] unsigned inkling_draft_history_groups(unsigned owners, unsigned position_end, unsigned window, unsigned units) {
  unsigned shards = history_shards(owners, position_end, window);
  return resident_groups(owners * kv_heads * shards, units);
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

struct History {
  // First position retained in the owner's logical sequence.
  unsigned start;
  // Committed positions preceding the eight tentative positions.
  unsigned committed;
  // First tentative position in the owner's compact block.
  unsigned first_row;
  // First channel of this KV head in a compact token row.
  unsigned channel;
  // BF16 word offset of the draft field within a page or a private endpoint.
  unsigned field;
  // Shared page words per position, or BF16 words in a sliding K/V head pair.
  unsigned stride;
  // Page-table origin in u32 words, or sliding endpoint origin in BF16 words.
  Size origin;
  // Full attention uses shared pages; sliding attention uses a private ring.
  bool paged;
};

struct KeyValue {
  // First key channel in this head.
  const BFloat* key;
  // First value channel in this head.
  const BFloat* value;
};

// Both schedules read identical committed and tentative positions. The full
// history has a separate V plane, while the private ring interleaves K and V.
LOOM_INLINE static KeyValue history_row(History history, unsigned position, const Word64* origins, const BFloat* cache, const BFloat* key, const BFloat* block_kv) {
  if (position < history.committed) {
    unsigned logical = history.start + position;
    unsigned head = history.channel / head_width;
    if (history.paged) {
      const unsigned* pages = reinterpret_cast<const unsigned*>(origins) + history.origin;
      unsigned physical = pages[logical / page_tokens] * page_tokens + logical % page_tokens;
      const BFloat* k = cache + paged_key_word(physical, history.field, history.stride, head);
      return {k, k + kv_width};
    }
    const BFloat* k = cache + history.origin + sliding_key_word(logical, history.field, history.stride, head);
    return {k, k + head_width};
  }
  Size row = history.first_row + position - history.committed;
  return {key + row * kv_width + history.channel,
          block_kv + row * (2 * kv_width) + kv_width + history.channel};
}

// Each of the eight subgroups owns one tentative position. Widths below 32
// cover a value head in stripes while sharing its full-width dot product.
LOOM_INLINE static void attend_subgroups(History history, unsigned begin, unsigned end, unsigned shard, unsigned shards, const Word64* origins, const BFloat* cache, const BFloat* query, const BFloat* key, const BFloat* block_kv, float* partial, BFloat* output) {
  constexpr unsigned columns_per_lane = 4;
  BFloat* tile = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(2 * block_rows * head_width);
  unsigned lane = kernel::subgroup::lane_id(), width = kernel::subgroup::size();
  unsigned thread = kernel::workitem::id.x, threads = width * block_rows;
  unsigned position = kernel::subgroup::id();
  Size first_query = Size(history.first_row + position) * query_heads + history.channel / head_width * queries_per_key;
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
      for (unsigned packet = thread; packet < used * packets_per_head; packet += threads) {
        unsigned i = packet * packet_elements;
        unsigned position = first + i / head_width;
        KeyValue row = history_row(history, position, origins, cache, key, block_kv);
        copy_history_packet(tile + i, row.key + i % head_width);
        copy_history_packet(tile + block_rows * head_width + i, row.value + i % head_width);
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

LOOM_INLINE static Accumulator add_values(const Operand* values, Operand weights, Operand remainder, Accumulator prior) {
  Operand v = matrix::load_operand(values);
  return matrix::multiply(remainder, v, matrix::multiply(weights, v, prior));
}

LOOM_INLINE static void publish_value(float sum, float mass, unsigned shards, BFloat* output, float* partial, unsigned column) {
  if (shards == 1) output[column] = BFloat(sum / mass);
  else partial[column] = sum;
}

// Two 16-row fragments cover the eight tentative positions and the three
// queries sharing each KV head. Each 16-key page crosses global memory once
// for all 24 queries. The second product retains the BF16 rounding remainder
// of each probability while accumulating values in FP32.
LOOM_INLINE static void attend_matrix(History history, unsigned begin, unsigned end, unsigned shard, unsigned shards, const Word64* origins, const BFloat* cache, const BFloat* query, const BFloat* key, const BFloat* block_kv, float* partial, BFloat* output, Operand* keys, BFloat* values) {
  unsigned thread = kernel::workitem::id.x, wave = kernel::subgroup::id(), lane = kernel::subgroup::lane_id();
  unsigned column = lane % 16, half = lane / 16;
  unsigned query_index = 16 * wave + column;
  if (query_index >= block_rows * queries_per_key) query_index = 0;
  unsigned first_head = history.channel / head_width * queries_per_key;
  Size query_row = Size(history.first_row + query_index / queries_per_key) * query_heads + first_head + query_index % queries_per_key;
  const auto* q = reinterpret_cast<const Operand*>(query + query_row * head_width);
  Operand q0 = matrix::load_operand(q), q1 = matrix::load_operand(q + 1), q2 = matrix::load_operand(q + 2), q3 = matrix::load_operand(q + 3);
  Operand q4 = matrix::load_operand(q + 4), q5 = matrix::load_operand(q + 5), q6 = matrix::load_operand(q + 6), q7 = matrix::load_operand(q + 7);
  Accumulator peak{}, mass{}, sum0{}, sum1{}, sum2{}, sum3{}, sum4{}, sum5{}, sum6{}, sum7{};
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) peak[i] = -1.e30f;
  for (unsigned first = begin; first < end; first += 16) {
    for (unsigned entry = thread; entry < 128; entry += 64) {
      unsigned token = entry / 8, packet = entry % 8;
      unsigned position = first + token < end ? first + token : first;
      KeyValue row = history_row(history, position, origins, cache, key, block_kv);
      keys[entry] = reinterpret_cast<const Operand*>(row.key)[packet];
      Operand v = reinterpret_cast<const Operand*>(row.value)[packet];
      [[loom::unroll]] for (unsigned i = 0; i < 16; ++i) values[(16 * packet + i) * 16 + token] = v[i];
    }
    kernel::workgroup::barrier();
    const Operand* k = keys + column * 8;
    Accumulator score = matrix::multiply(q0, matrix::load_operand(k), {});
    score = matrix::multiply(q1, matrix::load_operand(k + 1), score);
    score = matrix::multiply(q2, matrix::load_operand(k + 2), score);
    score = matrix::multiply(q3, matrix::load_operand(k + 3), score);
    score = matrix::multiply(q4, matrix::load_operand(k + 4), score);
    score = matrix::multiply(q5, matrix::load_operand(k + 5), score);
    score = matrix::multiply(q6, matrix::load_operand(k + 6), score);
    score = matrix::multiply(q7, matrix::load_operand(k + 7), score);
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) score[i] = first + column < end ? score[i] * 0.08838834764831844f : -1.e30f;
    Accumulator next = loom::vector::maxnumf(peak, score);
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) next = loom::vector::maxnumf(next, kernel::subgroup::shuffle_xor(next, 1u << i, 16).value);
    Accumulator scale{}, p{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
      scale[i] = approximate::expf(peak[i] - next[i]);
      p[i] = approximate::expf(score[i] - next[i]);
    }
    peak = next;
    mass = mass * scale + p;
    Operand weights = matrix::repack_lhs(p);
    Operand remainder = matrix::repack_lhs(p - loom::convert<Accumulator>(loom::convert<matrix::BFloat16x8>(p)));
    const auto* v = reinterpret_cast<const Operand*>(values) + column;
    sum0 = add_values(v, weights, remainder, sum0 * scale);
    sum1 = add_values(v + 16, weights, remainder, sum1 * scale);
    sum2 = add_values(v + 32, weights, remainder, sum2 * scale);
    sum3 = add_values(v + 48, weights, remainder, sum3 * scale);
    sum4 = add_values(v + 64, weights, remainder, sum4 * scale);
    sum5 = add_values(v + 80, weights, remainder, sum5 * scale);
    sum6 = add_values(v + 96, weights, remainder, sum6 * scale);
    sum7 = add_values(v + 112, weights, remainder, sum7 * scale);
    kernel::workgroup::barrier();
  }
  [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) mass += kernel::subgroup::shuffle_xor(mass, 1u << i, 16).value;
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
    unsigned r = matrix::row(16 * wave, half, i);
    if (r < block_rows * queries_per_key) {
      Size row = Size(history.first_row + r / queries_per_key) * query_heads + first_head + r % queries_per_key;
      BFloat* result = output + row * head_width;
      float* record = partial + (row * shards + shard) * partial_words;
      publish_value(sum0[i], mass[i], shards, result, record, column);
      publish_value(sum1[i], mass[i], shards, result, record, column + 16);
      publish_value(sum2[i], mass[i], shards, result, record, column + 32);
      publish_value(sum3[i], mass[i], shards, result, record, column + 48);
      publish_value(sum4[i], mass[i], shards, result, record, column + 64);
      publish_value(sum5[i], mass[i], shards, result, record, column + 80);
      publish_value(sum6[i], mass[i], shards, result, record, column + 96);
      publish_value(sum7[i], mass[i], shards, result, record, column + 112);
      if (shards > 1 && column == 0) {
        record[head_width] = peak[i];
        record[head_width + 1] = mass[i];
      }
    }
  }
}

// The first half of lengths contains compact prefix lengths. The second maps
// each owner to its resident page table or sliding endpoint.
LOOM_DEVICE [[loom::inline]] void inkling_draft_attend_body(bool use_matrix, const unsigned* epoch, unsigned window, bool paged, unsigned field, unsigned stride, const unsigned* lengths, const Word64* origins, const BFloat* cache, const BFloat* query, const BFloat* key, const BFloat* block_kv, float* partial, BFloat* output) {
  Operand* keys = loom::buffer::alloca<Operand, loom::memory_space::workgroup, 32>(16 * 8);
  BFloat* values = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 2>(head_width * 16);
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
    History range{length - history, history, owner * block_rows, head * head_width, field, stride, source, paged};
    if (use_matrix) attend_matrix(range, begin, end, shard, shards, origins, cache, query, key, block_kv, partial, output, keys, values);
    else attend_subgroups(range, begin, end, shard, shards, origins, cache, query, key, block_kv, partial, output);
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
