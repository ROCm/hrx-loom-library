// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_sharing.h"

#include <loomcxx/math.h>
#include <loomcxx/target.h>

namespace attention = inkling::attention;
namespace history = inkling::history;
namespace kernel = loom::kernel;
namespace approx = loom::scalar::approximate;
using BFloat = std::bfloat16_t;
using Four = float __attribute__((ext_vector_type(4)));
using Packet = BFloat __attribute__((ext_vector_type(4)));
using Word64 = unsigned long long;
using Size = history::Size;

constexpr unsigned channels = history::head_channels;
constexpr unsigned heads = 3 * history::kv_heads;
constexpr unsigned hidden = heads * channels;
constexpr unsigned relative_channels = 16;
constexpr unsigned query_width = channels + relative_channels;
constexpr unsigned gate_origin = 5120;
constexpr unsigned projection_width = 8576;
constexpr unsigned aux_width = 88;
constexpr unsigned keys_per_row = history::kv_heads * channels;
constexpr unsigned streams = 4;

LOOM_INLINE static unsigned minimum(unsigned a, unsigned b) { return a < b ? a : b; }

// One shard of a single query head. The numerator and mass are scaled
// relative to the peak so they can be rescaled together at reduction.
struct Partial {
  // Unnormalized weighted value for each output channel.
  float values[channels];
  // Largest attention score in this shard, including its sink if present.
  float peak;
  // Sum of the exponential weights relative to the peak.
  float mass;
};

LOOM_INLINE static void publish(float sum, float mass, BFloat gate, BFloat* output) {
  float attended = float(BFloat(sum / mass));
  *output = BFloat(attended * (1.f / (1.f + approx::expf(-float(gate)))));
}

static kernel::configuration combine_grid(unsigned rows, unsigned longest, unsigned spans, unsigned units) {
  unsigned groups = attention::use_prompt_tiles(rows, spans) || attention::history_shards(rows, longest) <= 1 ? 0 : minimum(rows * heads, units * 8);
  return {{groups, 1, 1}, {loom::target::subgroup::size(), 1, 1}};
}

[[loom::kernel(combine_grid)]] void inkling_attention_combine(bool full, const unsigned* epoch, const unsigned* coordinates, const BFloat* projection, const Partial* partials, BFloat* output) {
  unsigned rows = epoch[0], longest = epoch[1];
  bool matrix = full && attention::use_matrix_verification(rows, epoch[2], longest);
  unsigned stride = matrix ? attention::verification_shards(rows, longest) : attention::history_shards(rows, longest);
  unsigned lane = kernel::subgroup::lane_id(), width = kernel::subgroup::size();
  for (unsigned work = kernel::workgroup::id.x; work < rows * heads; work += unsigned(kernel::workgroup::count.x)) {
    unsigned row = work / heads, head = work % heads;
    unsigned shards = matrix ? stride : attention::history_shards(rows, coordinates[4 * row + 1] + 1);
    if (shards <= 1) continue;
    const Partial* parts = partials + Size(work) * stride;
    float peak = parts[0].peak;
    for (unsigned shard = 1; shard < shards; ++shard) peak = loom::scalar::maxnumf(peak, parts[shard].peak);
    for (unsigned stripe = 0; stripe < channels; stripe += 4 * width) {
      float mass = 0.f;
      Four sum{};
      for (unsigned shard = 0; shard < shards; ++shard) {
        float scale = approx::expf(parts[shard].peak - peak);
        mass += scale * parts[shard].mass;
        [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
          unsigned column = stripe + lane + i * width;
          if (column < channels) sum[i] += scale * parts[shard].values[column];
        }
      }
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
        unsigned column = stripe + lane + i * width;
        if (column < channels) {
          unsigned channel = head * channels + column;
          publish(sum[i], mass, projection[row * projection_width + gate_origin + channel], output + row * hidden + channel);
        }
      }
    }
  }
}

struct Range {
  // First visible position assigned to the shard.
  unsigned begin;
  // Exclusive end of the shard's positions.
  unsigned end;
};

LOOM_INLINE static Range partition(unsigned begin, unsigned end, unsigned shards, unsigned shard) {
  unsigned length = end - begin, per_shard = length / shards, remainder = length % shards;
  unsigned first = begin + per_shard * shard + minimum(shard, remainder);
  return {first, first + per_shard + unsigned(shard < remainder)};
}

struct Row {
  // Physical session slot whose committed history is visible to the row.
  unsigned slot;
  // Absolute position of the first tentative key in this span.
  unsigned start;
  // Index of the span's first tentative key in the staged packet.
  unsigned first;
  // Target attention visit selecting the shared plane or private ring.
  unsigned visit;
  // K/V head shared by three adjacent query heads.
  unsigned head;
};

struct Position {
  // Base of either the linear key or one transposed page-head record.
  const BFloat* base;
  // Distance to V in BF16 words for a linear row. Zero identifies a page.
  unsigned value_offset;
  // Position inside a physical 16-token page.
  unsigned time;
};

LOOM_INLINE static const BFloat* staged_head(Row row, unsigned position, const BFloat* staged) {
  return staged + Size(row.first + (position - row.start)) * (2 * keys_per_row) + row.head * channels;
}

LOOM_INLINE static const BFloat* page_head(HistoryGeometry geometry, Row row, unsigned position, const Word64* origins, const BFloat* cache) {
  unsigned page = history::page_map(origins, row.slot)[position / history::page_positions];
  return cache + history::page_word(geometry, page) + history::page_head(geometry, row.visit, row.head);
}

LOOM_INLINE static Position read_position(HistoryGeometry geometry, Row row, unsigned position, bool full, const Word64* origins, const BFloat* staged, const BFloat* cache) {
  if (position >= row.start) return {staged_head(row, position, staged), keys_per_row, 0};
  if (full) return {page_head(geometry, row, position, origins, cache), 0, position % history::page_positions};
  Size ring = history::readable_endpoint(origins, row.slot, row.start) + history::window_head(geometry, row.visit, row.head);
  return {cache + ring + Size(position % geometry.window_slots) * (2 * channels), channels, 0};
}

LOOM_INLINE static BFloat decoded_value(loom::type::float8_e4m3fn_t code) {
  unsigned bits = __builtin_bit_cast(unsigned char, code);
  unsigned magnitude = bits & 0x7fu;
  // In FP16 the aligned E4M3 fields represent the input divided by 256.
  // Magnitude 127 uses the FP16 NaN exponent; signed zeros and subnormals
  // use the same shift as other finite encodings.
  unsigned half = ((bits & 0x80u) << 8) | (magnitude << 7) | (((magnitude + 1u) & 0x80u) << 7);
  return BFloat(float(__builtin_bit_cast(std::float16_t, static_cast<unsigned short>(half))) * (256.f / history::value_gain));
}

LOOM_INLINE static Packet key_packet(Position position, unsigned first) {
  if (position.value_offset) return reinterpret_cast<const Packet*>(position.base)[first / 4];
  if (history::compact) {
    using Codes = signed char __attribute__((ext_vector_type(4)));
    const auto& page = *reinterpret_cast<const history::CompactPageHead*>(position.base);
    Codes codes = *reinterpret_cast<const Codes*>(&page.keys[first / 16][position.time][first % 16]);
    return loom::convert<Packet>(loom::convert<Four>(codes) * float(page.key_scales[position.time]));
  }
  const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(position.base);
  return *reinterpret_cast<const Packet*>(&page.keys[first / 16][position.time][first % 16]);
}

LOOM_INLINE static Packet value_packet(Position position, unsigned first) {
  if (position.value_offset) return reinterpret_cast<const Packet*>(position.base + position.value_offset)[first / 4];
  Packet values{};
  if (history::compact) {
    const auto& page = *reinterpret_cast<const history::CompactPageHead*>(position.base);
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) values[i] = decoded_value(page.values[first + i][position.time]);
  } else {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(position.base);
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) values[i] = page.values[first + i][position.time];
  }
  return values;
}

struct Query {
  // Four query channels held in this lane.
  Four key;
  // Learned query coefficient for one of the sixteen relative-position channels.
  float relative;
};

struct State {
  // Four unnormalized output channels held in this lane.
  Four sum;
  // Largest score observed in this stream.
  float peak;
  // Sum of the exponential weights relative to the peak.
  float mass;
};

LOOM_INLINE static State initial_state(bool has_sink, BFloat sink) {
  return {{}, has_sink ? float(sink) : -loom::infinity(), has_sink ? 1.f : 0.f};
}

LOOM_INLINE static float dot(Four query, Four key) {
  Four product = query * key;
  return product[0] + product[1] + product[2] + product[3];
}

LOOM_INLINE static State attend(State prior, float key_dot, float relative_dot, Four values) {
  float score = kernel::subgroup::reduce::addf(key_dot * .08838834765f + relative_dot);
  float peak = loom::scalar::maxnumf(prior.peak, score);
  float keep = approx::expf(prior.peak - peak), take = approx::expf(score - peak);
  return {prior.sum * keep + values * take, peak, prior.mass * keep + take};
}

// A lane owns a contiguous four-channel packet.
LOOM_INLINE static Query read_query(const BFloat* source, unsigned lane) {
  Four key{};
  if (lane < channels / 4) key = loom::convert<Four>(reinterpret_cast<const Packet*>(source)[lane]);
  return {key, lane < relative_channels ? float(source[channels + lane]) : 0.f};
}

// A row with a single shard can publish its gated output immediately.
LOOM_INLINE static void write_state(State state, unsigned row, unsigned head, unsigned stride, unsigned shard, unsigned live, unsigned first, unsigned lane, const BFloat* projection, Partial* partials, BFloat* output) {
  Partial* part = partials + (Size(row * heads + head) * stride + shard);
  if (first < channels) {
    if (live == 1) {
      unsigned channel = head * channels + first;
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i)
        publish(state.sum[i], state.mass, projection[row * projection_width + gate_origin + channel + i], output + row * hidden + channel + i);
    } else {
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) part->values[first + i] = state.sum[i];
    }
  }
  if (live > 1 && lane == 0) {
    part->peak = state.peak;
    part->mass = state.mass;
  }
}

LOOM_INLINE static void synchronize() {
  kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
}

LOOM_INLINE static void save_stream(State state, Partial* stream, unsigned first, unsigned lane) {
  if (lane == 0) {
    stream->peak = state.peak;
    stream->mass = state.mass;
  }
  if (first < channels) {
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) stream->values[first + i] = state.sum[i];
  }
}

LOOM_INLINE static State merge_streams(const Partial* parts, unsigned first) {
  float peak = parts[0].peak;
  [[loom::unroll]] for (unsigned i = 1; i < streams; ++i) peak = loom::scalar::maxnumf(peak, parts[3 * i].peak);
  State result{{}, peak, 0.f};
  [[loom::unroll]] for (unsigned i = 0; i < streams; ++i) {
    const auto& part = parts[3 * i];
    float gain = part.mass > 0.f ? approx::expf(part.peak - peak) : 0.f;
    result.mass += part.mass * gain;
    if (first < channels) {
      [[loom::unroll]] for (unsigned j = 0; j < 4; ++j) result.sum[j] += part.values[first + j] * gain;
    }
  }
  return result;
}

LOOM_INLINE static void score_row(HistoryGeometry geometry, bool full, Row span, unsigned row, unsigned position, unsigned stride, unsigned shard, unsigned live, const Word64* origins, const BFloat* projection, const BFloat* qr, const BFloat* aux, const BFloat* staged, const BFloat* cache, const float* relative, Partial* partials, BFloat* output, Partial* reductions) {
  unsigned width = kernel::subgroup::size(), lane = kernel::subgroup::lane_id(), stream = kernel::subgroup::id();
  unsigned seen = position + 1;
  Range range = partition(full || seen <= attention::bias_window ? 0 : seen - attention::bias_window, seen, live, shard);
  unsigned head = 3 * span.head;
  const BFloat* queries = qr + Size(row * heads + head) * query_width;
  const BFloat* sink = aux + row * aux_width + head;
  Query q0 = read_query(queries, lane);
  Query q1 = read_query(queries + query_width, lane);
  Query q2 = read_query(queries + 2 * query_width, lane);
  // A narrow subgroup covers the output in stripes. Each stripe uses the
  // full 128-channel dot product. Wave32 and wave64 need just one stripe.
  for (unsigned stripe = 0; stripe < channels; stripe += 4 * width) {
    bool first = shard == 0 && stream == 0;
    State s0 = initial_state(first, sink[0]), s1 = initial_state(first, sink[1]), s2 = initial_state(first, sink[2]);
    for (unsigned key = range.begin + stream; key < range.end; key += streams) {
      Position sample = read_position(geometry, span, key, full, origins, staged, cache);
      unsigned first_channel = 4 * lane;
      Four k{}, v{};
      if (first_channel < channels) k = loom::convert<Four>(key_packet(sample, first_channel));
      if (stripe + first_channel < channels) v = loom::convert<Four>(value_packet(sample, stripe + first_channel));
      float a = dot(q0.key, k), b = dot(q1.key, k), c = dot(q2.key, k);
      for (unsigned column = first_channel + 4 * width; column < channels; column += 4 * width) {
        Four extra = loom::convert<Four>(key_packet(sample, column));
        a += dot(loom::convert<Four>(*reinterpret_cast<const Packet*>(queries + column)), extra);
        b += dot(loom::convert<Four>(*reinterpret_cast<const Packet*>(queries + query_width + column)), extra);
        c += dot(loom::convert<Four>(*reinterpret_cast<const Packet*>(queries + 2 * query_width + column)), extra);
      }
      unsigned distance = position - key;
      float bias = distance < attention::bias_window && lane < relative_channels ? relative[distance * relative_channels + lane] : 0.f;
      float ra = q0.relative * bias, rb = q1.relative * bias, rc = q2.relative * bias;
      for (unsigned column = lane + width; column < relative_channels; column += width) {
        float extra = distance < attention::bias_window ? relative[distance * relative_channels + column] : 0.f;
        ra += float(queries[channels + column]) * extra;
        rb += float(queries[query_width + channels + column]) * extra;
        rc += float(queries[2 * query_width + channels + column]) * extra;
      }
      s0 = attend(s0, a, ra, v);
      s1 = attend(s1, b, rb, v);
      s2 = attend(s2, c, rc, v);
    }
    save_stream(s0, reductions + 3 * stream, stripe + lane * 4, lane);
    save_stream(s1, reductions + 3 * stream + 1, stripe + lane * 4, lane);
    save_stream(s2, reductions + 3 * stream + 2, stripe + lane * 4, lane);
    synchronize();
    if (stream < 3) {
      State merged = merge_streams(reductions + stream, stripe + lane * 4);
      write_state(merged, row, head + stream, stride, shard, live, stripe + lane * 4, lane, projection, partials, output);
    }
    synchronize();
  }
}

// Four neighboring queries reuse committed K/V once per tile. A tile that
// crosses a session boundary stages each session's history separately.
LOOM_INLINE static void score_neighbors(HistoryGeometry geometry, unsigned visit, unsigned rows, unsigned stride, const Word64* origins, const unsigned* coordinates, const BFloat* projection, const BFloat* qr, const BFloat* aux, const BFloat* staged, const BFloat* cache, const float* relative, Partial* partials, BFloat* output, Packet* keys, Packet* values) {
  constexpr unsigned packets = channels / 4;
  unsigned lane = kernel::subgroup::lane_id(), width = kernel::subgroup::size(), wave = kernel::subgroup::id();
  unsigned thread = kernel::workitem::id.x;
  unsigned tasks = (rows + streams - 1) / streams * history::kv_heads * stride;
  for (unsigned work = kernel::workgroup::id.x; work < tasks; work += unsigned(kernel::workgroup::count.x)) {
    unsigned kh = work % history::kv_heads, head = 3 * kh, shard = work / history::kv_heads % stride;
    unsigned tile = work / history::kv_heads / stride * streams, finish = minimum(tile + streams, rows);
    for (unsigned first = tile; first < finish;) {
      const unsigned* coordinate = coordinates + 4 * first;
      unsigned position = coordinate[1], origin = coordinate[2], count = minimum(finish - first, coordinate[3] - position);
      // Partition endpoints advance monotonically while the number of
      // partitions stays fixed. Split at a page boundary only while a
      // newly visible page would increase that count.
      unsigned live = attention::history_shards(rows, position + 1);
      if (live < stride) count = minimum(count, history::page_positions - position % history::page_positions);
      if (shard >= live) {
        first += count;
        continue;
      }
      Row span{coordinate[0], position - (first - origin), origin, visit, kh};
      unsigned index = minimum(wave, count - 1), row = first + index, seen = position + index + 1;
      Range active = partition(0, seen, live, shard);
      if (wave >= count) active.end = 0;
      Range tile_range{partition(0, position + 1, live, shard).begin, partition(0, position + count, live, shard).end};
      const BFloat* queries = qr + Size(row * heads + head) * query_width;
      Query q0 = read_query(queries, lane);
      Query q1 = read_query(queries + query_width, lane);
      Query q2 = read_query(queries + 2 * query_width, lane);
      const BFloat* sink = aux + row * aux_width + head;
      State s0 = initial_state(shard == 0, sink[0]), s1 = initial_state(shard == 0, sink[1]), s2 = initial_state(shard == 0, sink[2]);
      for (unsigned base = tile_range.begin; base < tile_range.end; base += history::page_positions) {
        unsigned positions = minimum(history::page_positions, tile_range.end - base);
        for (unsigned entry = thread; entry < positions * packets; entry += streams * width) {
          unsigned position = base + entry / packets, channel = (entry % packets) * 4;
          if (position >= span.start) {
            const BFloat* source = staged_head(span, position, staged) + channel;
            keys[entry] = *reinterpret_cast<const Packet*>(source);
            values[entry] = *reinterpret_cast<const Packet*>(source + keys_per_row);
          } else {
            Position page{page_head(geometry, span, position, origins, cache), 0, position % history::page_positions};
            keys[entry] = key_packet(page, channel);
            values[entry] = value_packet(page, channel);
          }
        }
        synchronize();
        unsigned from = base > active.begin ? base : active.begin, to = minimum(base + positions, active.end);
        for (unsigned key = from; key < to; ++key) {
          unsigned entry = (key - base) * packets + lane;
          Four k{}, v{};
          if (lane < packets) {
            k = loom::convert<Four>(keys[entry]);
            v = loom::convert<Four>(values[entry]);
          }
          unsigned distance = seen - 1 - key;
          float bias = distance < attention::bias_window && lane < relative_channels ? relative[distance * relative_channels + lane] : 0.f;
          s0 = attend(s0, dot(q0.key, k), q0.relative * bias, v);
          s1 = attend(s1, dot(q1.key, k), q1.relative * bias, v);
          s2 = attend(s2, dot(q2.key, k), q2.relative * bias, v);
        }
        synchronize();
      }
      if (wave < count) {
        write_state(s0, row, head, stride, shard, live, 4 * lane, lane, projection, partials, output);
        write_state(s1, row, head + 1, stride, shard, live, 4 * lane, lane, projection, partials, output);
        write_state(s2, row, head + 2, stride, shard, live, 4 * lane, lane, projection, partials, output);
      }
      first += count;
    }
  }
}

static kernel::configuration score_grid(unsigned rows, unsigned longest, unsigned spans, unsigned units, bool full) {
  bool matrix = attention::use_prompt_tiles(rows, spans) || (full && attention::use_matrix_verification(rows, spans, longest));
  unsigned groups = matrix ? 0 : minimum(rows * history::kv_heads * attention::history_shards(rows, longest), units * 8);
  return {{groups, 1, 1}, {streams * loom::target::subgroup::size(), 1, 1}};
}

[[loom::kernel(score_grid)]] void inkling_attention_score(bool full, unsigned visit, const Word64* origins, const unsigned* epoch, const unsigned* coordinates, const BFloat* projection, const BFloat* qr, const BFloat* aux, const BFloat* staged, const BFloat* cache, const float* relative, Partial* partials, BFloat* output) {
  auto geometry = inkling_target_kv_geometry();
  unsigned rows = epoch[0], longest = epoch[1], stride = attention::history_shards(rows, longest);
  if (full && rows >= streams * epoch[2] && rows < 16 && longest >= attention::bias_window && kernel::subgroup::size() >= 32) {
    LOOM_WORKGROUP Packet keys[history::page_positions * (channels / 4)];
    LOOM_WORKGROUP Packet values[history::page_positions * (channels / 4)];
    score_neighbors(geometry, visit, rows, stride, origins, coordinates, projection, qr, aux, staged, cache, relative, partials, output, keys, values);
    return;
  }
  LOOM_WORKGROUP Partial reductions[streams * 3];
  for (unsigned work = kernel::workgroup::id.x; work < rows * history::kv_heads * stride; work += unsigned(kernel::workgroup::count.x)) {
    unsigned head = work % history::kv_heads, shard = work / history::kv_heads % stride, row = work / history::kv_heads / stride;
    const unsigned* coordinate = coordinates + 4 * row;
    unsigned position = coordinate[1], live = attention::history_shards(rows, position + 1);
    if (shard < live) {
      Row span{coordinate[0], position - (row - coordinate[2]), coordinate[2], visit, head};
      score_row(geometry, full, span, row, position, stride, shard, live, origins, projection, qr, aux, staged, cache, relative, partials, output, reductions);
    }
  }
}
