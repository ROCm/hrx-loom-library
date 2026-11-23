// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_history.h"
#include "attention_sharing.h"
#include "matrix_fragment.h"

#include <loomcxx/math.h>
#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
namespace matrix = inkling::matrix;
namespace approx = loom::scalar::approximate;
using BFloat = matrix::BFloat;
using Operand = matrix::Operand;
using Half = matrix::HalfOperand;
using Accumulator = matrix::Accumulator;
using Float16 = float __attribute__((ext_vector_type(16)));
using Size = __SIZE_TYPE__;
using Word64 = unsigned long long;

constexpr unsigned page_positions = inkling::attention::page_tokens;
constexpr unsigned window = inkling::attention::bias_window;
using inkling::attention::prefix_threshold;
using inkling::attention::complete_prefix;
using inkling::attention::use_prompt_tiles;
constexpr unsigned kv_heads = 8;
constexpr unsigned query_heads = 24;
constexpr unsigned channels = 128;
constexpr unsigned kv_width = 2 * kv_heads * channels;
constexpr unsigned threads = 192;

LOOM_INLINE static unsigned minimum(unsigned a, unsigned b) { return a < b ? a : b; }

// Each packed interval owns the request-relative tiles whose first row is
// inside it. A tile may end in the next packed interval. This keeps all
// matrix columns on the same history without splitting a tile at a neighbor.
LOOM_INLINE static unsigned first_span_tile(const unsigned* coords, unsigned row, unsigned width) {
  const unsigned* coordinate = coords + row * 4;
  unsigned phase = (row - coordinate[2]) % width;
  return phase ? row + minimum(width - phase, coordinate[3] - coordinate[1]) : row;
}

// Short follow-ups at long context have too few query tiles to occupy the GPU.
// Each extra plane holds one partial per live row in the preallocated workspace.
LOOM_INLINE static unsigned prefix_ranges(unsigned rows, unsigned longest, unsigned units, unsigned capacity) {
  unsigned groups = ((rows + 63) / 64) * kv_heads;
  if (!groups || longest < 32768) return 1;
  unsigned planes = minimum(capacity / rows, minimum(8u, 4 * units / groups));
  return planes ? planes : 1;
}

static kernel::configuration prompt_grid(unsigned rows, unsigned spans, unsigned compute_units, unsigned longest, unsigned capacity, bool full) {
  unsigned groups = ((rows + 31) / 32) * kv_heads;
  unsigned budget = minimum(groups, compute_units * 8);
  unsigned ranges = full ? prefix_ranges(rows, longest, compute_units, capacity) : 1;
  return {{use_prompt_tiles(rows, spans) ? (budget + ranges - 1) / ranges : 0, ranges, 1}, {threads, 1, 1}};
}

// Full K/V pages keep each 16x16 key block or transposed value block contiguous.
// Sliding windows belong to a writable endpoint and have an adjacent K/V pair
// per position. Seven extra positions preserve history during draft verification.
LOOM_INLINE static Size window_head(HistoryGeometry geometry, const Word64* origins, unsigned slot, unsigned start, unsigned visit, unsigned head) {
  Size base = inkling::history::readable_endpoint(origins, slot, start);
  unsigned local = visit - visit / 6;
  return base + geometry.window_origin + Size(local * kv_heads + head) * geometry.window_slots * (2 * channels);
}

LOOM_INLINE static Operand key_operand(const Half* low, const Half* high, unsigned packet, unsigned column) {
  unsigned index = packet * 16 + (column + packet) % 16;
  return loom::vector::concat<0, Operand>(low[index], high[index]);
}

LOOM_INLINE static Accumulator accumulate_values(Operand high, Operand low, Operand values, Accumulator scaled) {
  return matrix::multiply(low, values, matrix::multiply(high, values, scaled));
}

LOOM_INLINE static void publish(Accumulator sum, Accumulator mass, BFloat* tile, unsigned channel, unsigned half) {
  Half normalized = loom::convert<Half>(sum / mass);
  [[loom::unroll]] for (unsigned element = 0; element < 8; ++element) {
    tile[matrix::row(0, half, element) * 384 + channel] = normalized[element];
  }
}

LOOM_INLINE static void synchronize() {
  kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
}

// Six waves share one K/V tile across 32 queries from a single request and
// the three query heads belonging to this K/V head.
[[loom::kernel(prompt_grid)]] void inkling_attention_prompt(bool full, unsigned visit, const Word64* origins, const unsigned* epoch, const unsigned* coords, const BFloat* projection, const BFloat* query_relative, const BFloat* aux, const BFloat* staged, const BFloat* cache, const float* relative, const float* partial, BFloat* output) {
  const auto geometry = inkling_target_kv_geometry();
  LOOM_WORKGROUP Half key_low[8 * 16];
  LOOM_WORKGROUP Half key_high[8 * 16];
  LOOM_WORKGROUP BFloat values[channels * 16];
  LOOM_WORKGROUP Operand bias_high[48];
  LOOM_WORKGROUP Operand bias_low[48];
  LOOM_WORKGROUP BFloat attended[16 * 3 * channels];
  unsigned thread = kernel::workitem::id.x, wave = kernel::subgroup::id(), lane = kernel::subgroup::lane_id();
  unsigned column = lane % 16, half = lane / 16, rows = epoch[0];
  unsigned ranges = kernel::workgroup::count.y;
  unsigned worker = unsigned(kernel::workgroup::id.x) * ranges + kernel::workgroup::id.y;
  unsigned workers = unsigned(kernel::workgroup::count.x) * ranges;
  for (unsigned task = worker; task < ((rows + 31) / 32) * kv_heads; task += workers) {
    unsigned h = task % kv_heads, band = wave / 3, head = wave % 3, qh = h * 3 + head;
    unsigned tile_start = task / kv_heads * 32, tile_end = minimum(tile_start + 32, rows);
    for (unsigned first = first_span_tile(coords, tile_start, 32); first < tile_end;) {
      unsigned slot = coords[4 * first], position = coords[4 * first + 1], packet_first = coords[4 * first + 2];
      unsigned count = minimum(32u, coords[4 * first + 3] - position);
      unsigned start = position - (first - packet_first), end = position + count;
      unsigned prefix = complete_prefix(start, position);
      unsigned first_key = full ? prefix : (position < window ? 0 : position + 1 - window);
      unsigned query_row = first + minimum(16 * band + column, count - 1);
      const auto* packets = reinterpret_cast<const Operand*>(query_relative + (query_row * query_heads + qh) * 144);
      // The publication tile is free until the last key. Holding the first
      // two K16 packets here leaves registers for the eight running value sums.
      if (lane < 16) {
        reinterpret_cast<Operand*>(attended)[wave * 16 + column] = packets[0];
        reinterpret_cast<Operand*>(attended)[96 + wave * 16 + column] = packets[1];
      }
      Operand query2 = matrix::load_operand(packets + 2), query3 = matrix::load_operand(packets + 3), query4 = matrix::load_operand(packets + 4);
      Operand query5 = matrix::load_operand(packets + 5), query6 = matrix::load_operand(packets + 6), query7 = matrix::load_operand(packets + 7), rel = matrix::load_operand(packets + 8);
      Accumulator peak{}, mass{}, sum0{}, sum1{}, sum2{}, sum3{}, sum4{}, sum5{}, sum6{}, sum7{};
      [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
        unsigned row = first + minimum(matrix::row(16 * band, half, i), count - 1);
        peak[i] = float(aux[row * 88 + qh]);
        mass[i] = column == 0 ? 1.f : 0.f;
      }
      if (full && prefix) {
        // The distant-prefix pass publishes 16 mass terms, one row maximum,
        // and 128 unnormalized value sums for each query head.
        [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
          unsigned row = first + minimum(matrix::row(16 * band, half, i), count - 1);
          Size record = (Size(row) * query_heads + qh) * 145;
          mass[i] = partial[record + column];
          peak[i] = partial[record + 16];
          sum0[i] = partial[record + 17 + column]; sum1[i] = partial[record + 33 + column];
          sum2[i] = partial[record + 49 + column]; sum3[i] = partial[record + 65 + column];
          sum4[i] = partial[record + 81 + column]; sum5[i] = partial[record + 97 + column];
          sum6[i] = partial[record + 113 + column]; sum7[i] = partial[record + 129 + column];
          if (ranges > 1) {
            Size plane_stride = Size(rows) * query_heads * 145;
            float maximum = peak[i];
            for (unsigned range = 1; range < ranges; ++range) {
              maximum = loom::scalar::maxnumf(maximum, partial[record + Size(range) * plane_stride + 16]);
            }
            // Each range used its own maximum for the softmax. Rescale both
            // the denominator and the value sums before adding recent keys.
            float scale = approx::expf(peak[i] - maximum);
            mass[i] *= scale;
            sum0[i] *= scale; sum1[i] *= scale; sum2[i] *= scale; sum3[i] *= scale;
            sum4[i] *= scale; sum5[i] *= scale; sum6[i] *= scale; sum7[i] *= scale;
            for (unsigned range = 1; range < ranges; ++range) {
              const float* next = partial + record + Size(range) * plane_stride;
              float weight = approx::expf(next[16] - maximum);
              mass[i] += weight * next[column];
              sum0[i] += weight * next[17 + column]; sum1[i] += weight * next[33 + column];
              sum2[i] += weight * next[49 + column]; sum3[i] += weight * next[65 + column];
              sum4[i] += weight * next[81 + column]; sum5[i] += weight * next[97 + column];
              sum6[i] += weight * next[113 + column]; sum7[i] += weight * next[129 + column];
            }
            peak[i] = maximum;
          }
        }
      }
      unsigned relative_begin = position >= window ? position + 1 - window : 0;
      unsigned plane = (visit / 6) * kv_heads + h;
      const unsigned* pages = reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(origins) + Size(origins[5 * slot + 4]));
      Size plane_origin = full ? Size(plane / 4) * geometry.page_stride + (plane % 4) * page_positions * 256 : window_head(geometry, origins, slot, start, visit, h);
      const BFloat* history = cache + plane_origin;
      for (unsigned key = first_key; key < end; key += 16) {
        bool has_relative = key + 15 >= relative_begin;
        Size page = full && key < start ? Size(pages[key / page_positions]) * page_positions * geometry.page_stride : 0;
        const BFloat* retained = history + page;
        unsigned residue = full ? 0 : key % geometry.window_slots;
        if (full && key + 16 <= start) {
          if (thread < 128) {
            unsigned packet = thread / 16, time = thread % 16, entry = packet * 16 + (time + packet) % 16;
            const auto* blocks = reinterpret_cast<const Operand*>(retained);
            Operand k = blocks[thread];
            key_low[entry] = loom::vector::slice<Half>(k, 0u);
            key_high[entry] = loom::vector::slice<Half>(k, 8u);
            reinterpret_cast<Operand*>(values)[thread] = blocks[128 + thread];
          }
        } else if (thread < 128) {
          unsigned time = thread % 16, packet = thread / 16, k = minimum(key + time, end - 1);
          unsigned index = residue + (k - key);
          index = index >= geometry.window_slots ? index - geometry.window_slots : index;
          const BFloat* memory = k >= start ? staged + Size(packet_first + k - start) * kv_width + h * channels : retained + index * 256;
          Operand k_values{}, v{};
          if (full && k < start) {
            k_values = reinterpret_cast<const Operand*>(retained)[packet * 16 + k % 16];
            [[loom::unroll]] for (unsigned j = 0; j < 16; ++j) v[j] = retained[2048 + (packet * 16 + j) * 16 + k % 16];
          } else {
            k_values = reinterpret_cast<const Operand*>(memory)[packet];
            v = reinterpret_cast<const Operand*>(memory + (k >= start ? 1024 : channels))[packet];
          }
          unsigned entry = packet * 16 + (time + packet) % 16;
          key_low[entry] = loom::vector::slice<Half>(k_values, 0u);
          key_high[entry] = loom::vector::slice<Half>(k_values, 8u);
          [[loom::unroll]] for (unsigned j = 0; j < 16; ++j) values[(packet * 16 + j) * 16 + time] = v[j];
        }
        if (has_relative && thread < 48) {
          int distance = int(position) - int(key) - 15 + int(thread);
          Float16 weights{};
          if (unsigned(distance) < window) weights = *reinterpret_cast<const Float16*>(relative + unsigned(distance) * 16);
          Operand high = loom::convert<Operand>(weights);
          bias_high[thread] = high;
          bias_low[thread] = loom::convert<Operand>(weights - loom::convert<Float16>(high));
        }
        synchronize();
        auto first_packet = reinterpret_cast<const Operand*>(attended)[wave * 16 + column];
        Accumulator dots = matrix::multiply(first_packet, key_operand(key_low, key_high, 0, column), {});
        dots = matrix::multiply(matrix::load_operand(reinterpret_cast<const Operand*>(attended) + 96 + wave * 16 + column), key_operand(key_low, key_high, 1, column), dots);
        dots = matrix::multiply(query2, key_operand(key_low, key_high, 2, column), dots);
        dots = matrix::multiply(query3, key_operand(key_low, key_high, 3, column), dots);
        dots = matrix::multiply(query4, key_operand(key_low, key_high, 4, column), dots);
        dots = matrix::multiply(query5, key_operand(key_low, key_high, 5, column), dots);
        dots = matrix::multiply(query6, key_operand(key_low, key_high, 6, column), dots);
        dots = matrix::multiply(query7, key_operand(key_low, key_high, 7, column), dots);
        Accumulator bias{};
        if (has_relative) {
          unsigned left = 16 * band + column, right = left + 16;
          auto lower = matrix::multiply(rel, bias_low[left], {}), upper = matrix::multiply(rel, bias_low[right], {});
          lower = matrix::multiply(rel, bias_high[left], lower);
          upper = matrix::multiply(rel, bias_high[right], upper);
          [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
            unsigned diagonal = matrix::row(15, half, i) - column;
            float lo = kernel::subgroup::shuffle_index(lower[i], diagonal % 16, 16).value;
            float hi = kernel::subgroup::shuffle_index(upper[i], diagonal % 16, 16).value;
            bias[i] = diagonal < 16 ? lo : hi;
          }
        }
        Accumulator score{};
        [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
          unsigned row = matrix::row(0, half, i), q = position + 16 * band + row, k = key + column;
          bool visible = 16 * band + row < count && k <= q && (full || q - k < window);
          score[i] = visible ? dots[i] * 0.08838834765f + bias[i] : -loom::infinity();
        }
        Accumulator next = loom::vector::maxnumf(peak, score);
        [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) next = loom::vector::maxnumf(next, kernel::subgroup::shuffle_xor(next, 1u << i, 16).value);
        Accumulator scale{}, probabilities{};
        [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
          scale[i] = approx::expf(peak[i] - next[i]);
          probabilities[i] = approx::expf(score[i] - next[i]);
        }
        peak = next;
        mass = mass * scale + probabilities;
        Operand hi = matrix::repack_lhs(probabilities);
        Operand lo = matrix::repack_lhs(probabilities - loom::convert<Accumulator>(loom::convert<Half>(probabilities)));
        const auto* v = reinterpret_cast<const Operand*>(values) + column;
        sum0 = accumulate_values(hi, lo, v[0], sum0 * scale); sum1 = accumulate_values(hi, lo, v[16], sum1 * scale);
        sum2 = accumulate_values(hi, lo, v[32], sum2 * scale); sum3 = accumulate_values(hi, lo, v[48], sum3 * scale);
        sum4 = accumulate_values(hi, lo, v[64], sum4 * scale); sum5 = accumulate_values(hi, lo, v[80], sum5 * scale);
        sum6 = accumulate_values(hi, lo, v[96], sum6 * scale); sum7 = accumulate_values(hi, lo, v[112], sum7 * scale);
        synchronize();
      }
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) mass += kernel::subgroup::shuffle_xor(mass, 1u << i, 16).value;
      for (unsigned part = 0; part < 2; ++part) {
        if (part == band) {
          unsigned channel = head * channels + column;
          publish(sum0, mass, attended, channel, half); publish(sum1, mass, attended, channel + 16, half);
          publish(sum2, mass, attended, channel + 32, half); publish(sum3, mass, attended, channel + 48, half);
          publish(sum4, mass, attended, channel + 64, half); publish(sum5, mass, attended, channel + 80, half);
          publish(sum6, mass, attended, channel + 96, half); publish(sum7, mass, attended, channel + 112, half);
        }
        synchronize();
        unsigned live = count > 16 * part ? minimum(count - 16 * part, 16) : 0;
        for (unsigned j = thread; j < live * 48; j += threads) {
          unsigned row = first + 16 * part + j / 48, channel = h * 384 + (j % 48) * 8;
          auto gates = loom::convert<Accumulator>(*reinterpret_cast<const Half*>(projection + row * 8576 + 5120 + channel));
          auto result = loom::convert<Accumulator>(reinterpret_cast<const Half*>(attended)[j]);
          Accumulator gated{};
          [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) gated[i] = result[i] * (1.f / (1.f + approx::expf(-gates[i])));
          *reinterpret_cast<Half*>(output + row * 3072 + channel) = loom::convert<Half>(gated);
        }
        synchronize();
      }
      first += count;
    }
  }
}

// The prefix kernel owns complete pairs of 16-token pages before the learned
// position-bias window. The prompt kernel merges its maximum, mass, and value
// sums before attending to the final keys.
static kernel::configuration prefix_grid(unsigned rows, unsigned spans, unsigned longest, unsigned units, unsigned capacity) {
  unsigned groups = ((rows + 63) / 64) * kv_heads;
  return {{use_prompt_tiles(rows, spans) && longest >= prefix_threshold ? minimum(groups, units * 8) : 0, prefix_ranges(rows, longest, units, capacity), 1}, {384, 1, 1}};
}

struct PageScores {
  // Scores for the earlier sixteen keys.
  Accumulator first;
  // Scores for the following sixteen keys.
  Accumulator second;
};

LOOM_INLINE static PageScores add_key_packet(PageScores dots, const Half* key_low, const Half* key_high, unsigned packet, unsigned column, Operand query) {
  return {matrix::multiply(key_operand(key_low, key_high, packet, column), query, dots.first),
          matrix::multiply(key_operand(key_low + 128, key_high + 128, packet, column), query, dots.second)};
}

LOOM_INLINE static Accumulator add_value_packet(const Half* low, const Half* high, unsigned index, Operand probability, Operand residual, Accumulator prior) {
  Operand value = loom::vector::concat<0, Operand>(low[index], high[index]);
  return matrix::multiply(value, residual, matrix::multiply(value, probability, prior));
}

struct PromptBand {
  // First packed input row. The epoch has a separate offset for scored outputs.
  unsigned first;
  // Live queries from one request in this matrix band.
  unsigned rows;
  // End of the complete, bias-free history for these queries.
  unsigned cutoff;
};

LOOM_INLINE static PromptBand shared_band(const unsigned* epoch, unsigned ordinal) {
  for (unsigned owner = 0; owner < epoch[2]; ++owner) {
    const unsigned* span = epoch + 10 + owner * 18;
    unsigned bands = (span[0] + 15) / 16;
    if (ordinal < bands) {
      unsigned local = ordinal * 16;
      return {span[4] + local, minimum(span[0] - local, 16), complete_prefix(span[1], span[1] + (local & ~31u))};
    }
    ordinal -= bands;
  }
  return {};
}

// Twelve waves reuse a page pair across four query bands and three heads.
// Queries occupy matrix columns. The result of K * Q becomes the right
// operand of V * P, so no transposed probability tile visits shared memory.
[[loom::kernel(prefix_grid)]] void inkling_attention_prefix(unsigned visit, const Word64* origins, const unsigned* epoch, const unsigned* coords, const BFloat* query_relative, const BFloat* aux, const BFloat* cache, float* partial, const inkling::attention::SharedHistory* plan) {
  const auto geometry = inkling_target_kv_geometry();
  LOOM_WORKGROUP Half key_low[256], key_high[256];
  LOOM_WORKGROUP Half value_low[256], value_high[256];
  LOOM_WORKGROUP Operand first_query[12 * 16];
  unsigned thread = kernel::workitem::id.x, wave = kernel::subgroup::id(), lane = kernel::subgroup::lane_id();
  unsigned column = lane % 16, half = lane / 16, band = wave / 3, rows = epoch[0];
  unsigned range = kernel::workgroup::id.y, ranges = kernel::workgroup::count.y;
  unsigned shared_pages = inkling::attention::can_share(epoch[2], epoch[1]) ? plan->pages : 0;
  unsigned scheduled_rows = shared_pages ? plan->prompt_bands * 16 : rows;
  for (unsigned task = kernel::workgroup::id.x; task < ((scheduled_rows + 63) / 64) * kv_heads; task += unsigned(kernel::workgroup::count.x)) {
    unsigned h = task % kv_heads, qh = h * 3 + wave % 3, begin = task / kv_heads * 64, end = minimum(begin + 64, scheduled_rows);
    for (unsigned tile = shared_pages ? begin : first_span_tile(coords, begin, 64); tile < end;) {
      unsigned slot, after, advance;
      PromptBand queries{};
      if (shared_pages) {
        slot = coords[0];
        after = shared_pages * page_positions;
        advance = 64;
        queries = shared_band(epoch, tile / 16 + band);
      } else {
        const unsigned* coordinate = coords + 4 * tile;
        slot = coordinate[0];
        unsigned position = coordinate[1], start = position - (tile - coordinate[2]);
        advance = minimum(64u, coordinate[3] - position);
        unsigned before = complete_prefix(start, position);
        after = advance > 32 ? complete_prefix(start, position + 32) : before;
        unsigned local = minimum(16 * band, advance - 1);
        queries = {tile + local, advance > 16 * band ? minimum(16u, advance - 16 * band) : 0, band < 2 ? before : after};
      }
      unsigned cutoff = queries.cutoff;
      if (after) {
        unsigned row = queries.first + (queries.rows ? minimum(column, queries.rows - 1) : 0u);
        const auto* query = reinterpret_cast<const Operand*>(query_relative + (row * query_heads + qh) * 144);
        if (lane < 16) first_query[wave * 16 + column] = query[0];
        Operand q1 = matrix::load_operand(query + 1), q2 = matrix::load_operand(query + 2), q3 = matrix::load_operand(query + 3), q4 = matrix::load_operand(query + 4);
        Operand q5 = matrix::load_operand(query + 5), q6 = matrix::load_operand(query + 6), q7 = matrix::load_operand(query + 7);
        float peak = float(aux[row * 88 + qh]);
        Accumulator mass{}, sum0{}, sum1{}, sum2{}, sum3{}, sum4{}, sum5{}, sum6{}, sum7{};
        // The learned sink contributes once across all ranges.
        mass[0] = range == 0 && half == 0 ? 1.f : 0.f;
        unsigned plane = visit / 6 * kv_heads + h;
        const auto* pages = reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(origins) + Size(origins[5 * slot + 4]));
        const BFloat* head = cache + Size(plane / 4) * geometry.page_stride + (plane % 4) * page_positions * 256;
        unsigned pairs = after / 32;
        unsigned first_key = (pairs * range / ranges) * 32;
        unsigned end_key = (pairs * (range + 1) / ranges) * 32;
        for (unsigned key = first_key; key < end_key; key += 32) {
          if (thread < 256) {
            unsigned which = thread / 128, piece = thread % 128, packet = piece / 16, time = piece % 16;
            Size offset = Size(pages[key / page_positions + which]) * page_positions * geometry.page_stride;
            const auto* blocks = reinterpret_cast<const Operand*>(head + offset);
            Operand keys = blocks[piece], values = blocks[128 + piece];
            unsigned skew = which * 128 + packet * 16 + (time + packet) % 16;
            key_low[skew] = loom::vector::slice<Half>(keys, 0u);
            key_high[skew] = loom::vector::slice<Half>(keys, 8u);
            // Consecutive lanes read consecutive 128-bit halves from each array.
            value_low[thread] = loom::vector::slice<Half>(values, 0u);
            value_high[thread] = loom::vector::slice<Half>(values, 8u);
          }
          synchronize();
          if (key < cutoff) {
            auto dots = add_key_packet({}, key_low, key_high, 0, column, first_query[wave * 16 + column]);
            dots = add_key_packet(dots, key_low, key_high, 1, column, q1);
            dots = add_key_packet(dots, key_low, key_high, 2, column, q2);
            dots = add_key_packet(dots, key_low, key_high, 3, column, q3);
            dots = add_key_packet(dots, key_low, key_high, 4, column, q4);
            dots = add_key_packet(dots, key_low, key_high, 5, column, q5);
            dots = add_key_packet(dots, key_low, key_high, 6, column, q6);
            dots = add_key_packet(dots, key_low, key_high, 7, column, q7);
            Accumulator scores0 = dots.first * 0.08838834765f, scores1 = dots.second * 0.08838834765f;
            float next = loom::vector::reduce::maxnumf(loom::vector::maxnumf(scores0, scores1), peak);
            next = loom::scalar::maxnumf(next, kernel::subgroup::shuffle_xor(next, 16u, 32u).value);
            float scale = approx::expf(peak - next);
            peak = next;
            [[loom::unroll]] for (unsigned page = 0; page < 2; ++page) {
              Accumulator scores = page == 0 ? scores0 : scores1, p{};
              [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) p[i] = approx::expf(scores[i] - next);
              float factor = page == 0 ? scale : 1.f;
              mass = mass * factor + p;
              Half rounded = loom::convert<Half>(p);
              Operand probability = matrix::repack_rhs(rounded);
              Operand residual = matrix::repack_rhs(loom::convert<Half>(p - loom::convert<Accumulator>(rounded)));
              unsigned at = page * 128 + column;
              sum0 = add_value_packet(value_low, value_high, at, probability, residual, sum0 * factor);
              sum1 = add_value_packet(value_low, value_high, at + 16, probability, residual, sum1 * factor);
              sum2 = add_value_packet(value_low, value_high, at + 32, probability, residual, sum2 * factor);
              sum3 = add_value_packet(value_low, value_high, at + 48, probability, residual, sum3 * factor);
              sum4 = add_value_packet(value_low, value_high, at + 64, probability, residual, sum4 * factor);
              sum5 = add_value_packet(value_low, value_high, at + 80, probability, residual, sum5 * factor);
              sum6 = add_value_packet(value_low, value_high, at + 96, probability, residual, sum6 * factor);
              sum7 = add_value_packet(value_low, value_high, at + 112, probability, residual, sum7 * factor);
            }
          }
          synchronize();
        }
        if (cutoff && column < queries.rows) {
          Size record = ((Size(range) * rows + row) * query_heads + qh) * 145;
          if (half == 0) partial[record + 16] = peak;
          [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
            unsigned component = matrix::row(0, half, i);
            partial[record + component] = mass[i];
            partial[record + 17 + component] = sum0[i]; partial[record + 33 + component] = sum1[i];
            partial[record + 49 + component] = sum2[i]; partial[record + 65 + component] = sum3[i];
            partial[record + 81 + component] = sum4[i]; partial[record + 97 + component] = sum5[i];
            partial[record + 113 + component] = sum6[i]; partial[record + 129 + component] = sum7[i];
          }
        }
        synchronize();
      }
      tile += advance;
    }
  }
}
