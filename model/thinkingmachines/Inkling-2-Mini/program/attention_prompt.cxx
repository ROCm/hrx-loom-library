// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_history.h"
#include "attention_sharing.h"
#include "matrix_fragment.h"

#include <loomcxx/math.h>
#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
namespace matrix = inkling::matrix;
namespace history = inkling::history;
namespace approx = loom::scalar::approximate;
using BFloat = matrix::BFloat;
using Operand = matrix::Operand;
using Half = matrix::HalfOperand;
using Accumulator = matrix::Accumulator;
using Float16 = float __attribute__((ext_vector_type(16)));
using ValueRow = std::float16_t __attribute__((ext_vector_type(16)));
using ValueHalf = std::float16_t __attribute__((ext_vector_type(8)));
using ValueWords = unsigned short __attribute__((ext_vector_type(16)));
using HalfWords = unsigned short __attribute__((ext_vector_type(8)));
using KeyPacket = signed char __attribute__((ext_vector_type(16)));
using ValuePacket = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(16)));
using Size = __SIZE_TYPE__;
using Word64 = unsigned long long;

constexpr unsigned page_positions = inkling::attention::page_tokens;
constexpr unsigned window = inkling::attention::bias_window;
using inkling::attention::prefix_threshold;
using inkling::attention::complete_prefix;
using inkling::attention::use_prompt_tiles;
constexpr unsigned kv_heads = inkling::history::kv_heads;
constexpr unsigned query_heads = 24;
constexpr unsigned channels = inkling::history::head_channels;
constexpr unsigned kv_width = 2 * kv_heads * channels;
constexpr unsigned threads = 192;
// In the distant prefix, multiplying probabilities by eight preserves more
// small softmax terms in FP16. Decode the values with the reciprocal factor.
constexpr float prefix_probability_gain = 8.f;

LOOM_INLINE static unsigned minimum(unsigned a, unsigned b) { return a < b ? a : b; }

LOOM_INLINE static Operand page_keys(const BFloat* base, unsigned packet, unsigned time) {
  if (!history::compact) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    return *reinterpret_cast<const Operand*>(page.keys[packet][time]);
  }
  const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
  auto codes = *reinterpret_cast<const KeyPacket*>(page.keys[packet][time]);
  return loom::convert<Operand>(loom::convert<Float16>(codes) * float(page.key_scales[time]));
}

// E4M3FN and FP16 share the ordering of their exponent and fraction fields.
// Aligning the three fraction bits yields the E4M3FN value divided by 256,
// including subnormals and signed zero. Magnitude 127 is the reserved NaN.
LOOM_INLINE static ValueRow decode_values(ValuePacket codes, float gain) {
  using Bytes = unsigned char __attribute__((ext_vector_type(16)));
  using Words = unsigned short __attribute__((ext_vector_type(16)));
  Words bits = loom::convert<Words>(__builtin_bit_cast(Bytes, codes));
  Words magnitude = bits & 0x7fu;
  Words sign = (bits & 0x80u) << 8;
  Words nan_exponent = ((magnitude + 1u) & 0x80u) << 7;
  ValueRow scaled = __builtin_bit_cast(ValueRow, sign | (magnitude << 7) | nan_exponent);
  return scaled * std::float16_t(gain * (256.f / history::value_gain));
}

// Shared memory holds the sixteen native 16-bit matrix operands, including
// their original BF16 exponent range in the BF16 specialization.
LOOM_INLINE static ValueWords page_values(const BFloat* base, unsigned channel, float gain) {
  if (!history::compact) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    return *reinterpret_cast<const ValueWords*>(page.values[channel]);
  }
  const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
  auto codes = *reinterpret_cast<const ValuePacket*>(page.values[channel]);
  return __builtin_bit_cast(ValueWords, decode_values(codes, gain));
}

// Only the last, partly retained page needs sixteen channels at one time.
// Complete pages load each transposed value packet in one read.
LOOM_INLINE static Operand tail_values(const BFloat* base, unsigned packet, unsigned time) {
  if (!history::compact) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    Operand values{};
    [[loom::unroll]] for (unsigned i = 0; i < 16; ++i) values[i] = page.values[packet * 16 + i][time];
    return values;
  }
  const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
  ValuePacket codes{};
  [[loom::unroll]] for (unsigned i = 0; i < 16; ++i) codes[i] = page.values[packet * 16 + i][time];
  return loom::convert<Operand>(decode_values(codes, 1.f));
}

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

LOOM_INLINE static Operand key_operand(const Half* low, const Half* high, unsigned packet, unsigned column) {
  unsigned index = packet * 16 + (column + packet) % 16;
  return loom::vector::concat<0, Operand>(low[index], high[index]);
}

struct Probability {
  // Native FP16 or BF16 matrix operand selected together with the values.
  ValueWords primary;
  // BF16 remainder of the FP32 probabilities in the two-product form.
  Operand remainder;
};

LOOM_INLINE static Probability probability_operand(Accumulator weights, float compact_gain) {
  if (history::compact) {
    auto half = loom::convert<ValueHalf>(weights * compact_gain);
    return {__builtin_bit_cast(ValueWords, matrix::repack_rhs<ValueRow>(half)), {}};
  }
  Half rounded = loom::convert<Half>(weights);
  Half remainder = loom::convert<Half>(weights - loom::convert<Accumulator>(rounded));
  return {__builtin_bit_cast(ValueWords, matrix::repack_rhs<Operand>(rounded)), matrix::repack_rhs<Operand>(remainder)};
}

LOOM_INLINE static Accumulator accumulate_values(ValueWords bits, Probability probability, Accumulator prior) {
  if (!history::compact) {
    Operand values = __builtin_bit_cast(Operand, bits);
    return matrix::multiply(values, probability.remainder, matrix::multiply(values, __builtin_bit_cast(Operand, probability.primary), prior));
  }
  ValueRow values = __builtin_bit_cast(ValueRow, bits), weights = __builtin_bit_cast(ValueRow, probability.primary);
  // Split-K layouts assign one eight-value half to each half-wave. Repacking
  // has already duplicated the native probability half.
  if (matrix::split_k()) {
    ValueHalf half = kernel::subgroup::lane_id() < 16 ? loom::vector::slice<ValueHalf>(values, 0u) : loom::vector::slice<ValueHalf>(values, 8u);
    return matrix::multiply_native(half, loom::vector::slice<ValueHalf>(weights, 0u), prior);
  }
  return matrix::multiply_native(values, weights, prior);
}

LOOM_INLINE static void publish(Accumulator sum, float mass, BFloat* row, unsigned channel, unsigned half) {
  Half normalized = loom::convert<Half>(sum / mass);
  [[loom::unroll]] for (unsigned element = 0; element < 8; ++element) {
    row[channel + matrix::row(0, half, element)] = normalized[element];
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
  LOOM_WORKGROUP unsigned short values[channels * 16];
  LOOM_WORKGROUP Operand bias_high[48];
  LOOM_WORKGROUP Operand bias_low[48];
  LOOM_WORKGROUP BFloat attended[16 * 3 * channels];
  constexpr unsigned query_packets = (threads / 32) * 16;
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
        reinterpret_cast<Operand*>(attended)[query_packets + wave * 16 + column] = packets[1];
      }
      Operand query2 = matrix::load_operand(packets + 2), query3 = matrix::load_operand(packets + 3), query4 = matrix::load_operand(packets + 4);
      Operand query5 = matrix::load_operand(packets + 5), query6 = matrix::load_operand(packets + 6), query7 = matrix::load_operand(packets + 7), rel = matrix::load_operand(packets + 8);
      float peak = float(aux[query_row * 88 + qh]);
      Accumulator mass{}, sum0{}, sum1{}, sum2{}, sum3{}, sum4{}, sum5{}, sum6{}, sum7{};
      mass[0] = half == 0 ? 1.f : 0.f;
      if (full && prefix) {
        // Both passes assign one query to a matrix column. Its prefix ranges
        // contribute 16 mass terms and 128 value sums relative to their peaks.
        Size record = (Size(query_row) * query_heads + qh) * 145;
        Size stride = Size(rows) * query_heads * 145;
        peak = partial[record + 16];
        for (unsigned range = 1; range < ranges; ++range) {
          peak = loom::scalar::maxnumf(peak, partial[record + Size(range) * stride + 16]);
        }
        mass = {};
        for (unsigned range = 0; range < ranges; ++range) {
          const float* source = partial + record + Size(range) * stride;
          float scale = ranges == 1 ? 1.f : approx::expf(source[16] - peak);
          [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
            unsigned component = matrix::row(0, half, i);
            mass[i] += source[component] * scale;
            sum0[i] += source[17 + component] * scale; sum1[i] += source[33 + component] * scale;
            sum2[i] += source[49 + component] * scale; sum3[i] += source[65 + component] * scale;
            sum4[i] += source[81 + component] * scale; sum5[i] += source[97 + component] * scale;
            sum6[i] += source[113 + component] * scale; sum7[i] += source[129 + component] * scale;
          }
        }
      }
      unsigned relative_begin = position >= window ? position + 1 - window : 0;
      const unsigned* pages = inkling::history::page_map(origins, slot);
      Size plane_origin = full ? inkling::history::page_head(geometry, visit, h) :
          inkling::history::readable_endpoint(origins, slot, start) + inkling::history::window_head(geometry, visit, h);
      const BFloat* head_memory = cache + plane_origin;
      for (unsigned key = first_key; key < end; key += 16) {
        bool has_relative = key + 15 >= relative_begin;
        Size page = full && key < start ? inkling::history::page_word(geometry, pages[key / page_positions]) : 0;
        const BFloat* retained = head_memory + page;
        unsigned residue = full ? 0 : key % geometry.window_slots;
        if (full && key + 16 <= start) {
          if (thread < 128) {
            unsigned packet = thread / 16, time = thread % 16, entry = packet * 16 + (time + packet) % 16;
            Operand k = page_keys(retained, packet, time);
            key_low[entry] = loom::vector::slice<Half>(k, 0u);
            key_high[entry] = loom::vector::slice<Half>(k, 8u);
            reinterpret_cast<ValueWords*>(values)[thread] = page_values(retained, thread, 1.f);
          }
        } else if (thread < 128) {
          unsigned time = thread % 16, packet = thread / 16, k = minimum(key + time, end - 1);
          unsigned index = residue + (k - key);
          index = index >= geometry.window_slots ? index - geometry.window_slots : index;
          const BFloat* memory = k >= start ? staged + Size(packet_first + k - start) * kv_width + h * channels : retained + index * 256;
          Operand k_values{};
          Operand v{};
          if (full && k < start) {
            k_values = page_keys(retained, packet, k % page_positions);
            v = tail_values(retained, packet, k % page_positions);
          } else {
            k_values = reinterpret_cast<const Operand*>(memory)[packet];
            v = reinterpret_cast<const Operand*>(memory + (k >= start ? 1024 : channels))[packet];
          }
          unsigned entry = packet * 16 + (time + packet) % 16;
          key_low[entry] = loom::vector::slice<Half>(k_values, 0u);
          key_high[entry] = loom::vector::slice<Half>(k_values, 8u);
          [[loom::unroll]] for (unsigned j = 0; j < 16; ++j) {
            values[(packet * 16 + j) * 16 + time] = history::compact ?
                __builtin_bit_cast(unsigned short, std::float16_t(v[j])) : __builtin_bit_cast(unsigned short, v[j]);
          }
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
        const Operand* queries = reinterpret_cast<const Operand*>(attended) + wave * 16 + column;
        Accumulator dots = matrix::multiply(key_operand(key_low, key_high, 0, column), matrix::load_operand(queries), {});
        dots = matrix::multiply(key_operand(key_low, key_high, 1, column), matrix::load_operand(queries + query_packets), dots);
        dots = matrix::multiply(key_operand(key_low, key_high, 2, column), query2, dots);
        dots = matrix::multiply(key_operand(key_low, key_high, 3, column), query3, dots);
        dots = matrix::multiply(key_operand(key_low, key_high, 4, column), query4, dots);
        dots = matrix::multiply(key_operand(key_low, key_high, 5, column), query5, dots);
        dots = matrix::multiply(key_operand(key_low, key_high, 6, column), query6, dots);
        dots = matrix::multiply(key_operand(key_low, key_high, 7, column), query7, dots);
        Accumulator bias{};
        if (has_relative) {
          unsigned distance = 16 * band + 15 - column;
          auto lower = matrix::multiply(bias_low[distance], rel, {});
          auto upper = matrix::multiply(bias_low[distance + 16], rel, {});
          lower = matrix::multiply(bias_high[distance], rel, lower);
          upper = matrix::multiply(bias_high[distance + 16], rel, upper);
          // A key row needs the score at distance query - key. Rotate the
          // distance rows by the query column in the unused half of attended.
          auto* diagonal = reinterpret_cast<float*>(reinterpret_cast<Operand*>(attended) + 2 * query_packets) + wave * 16 * 16;
          [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
            unsigned key_row = matrix::row(0, half, i) + column;
            diagonal[(key_row % 16) * 16 + column] = key_row < 16 ? lower[i] : upper[i];
          }
          synchronize();
          [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
            bias[i] = diagonal[matrix::row(0, half, i) * 16 + column];
          }
        }
        Accumulator score{};
        unsigned query = position + 16 * band + column;
        [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
          unsigned k = key + matrix::row(0, half, i);
          bool visible = 16 * band + column < count && k <= query && (full || query - k < window);
          score[i] = visible ? dots[i] * 0.08838834765f + bias[i] : -loom::infinity();
        }
        float next = loom::vector::reduce::maxnumf(score, peak);
        next = loom::scalar::maxnumf(next, kernel::subgroup::shuffle_xor(next, 16u, 32u).value);
        float scale = approx::expf(peak - next);
        peak = next;
        Accumulator probabilities{};
        [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) probabilities[i] = approx::expf(score[i] - next);
        mass = mass * scale + probabilities;
        Probability probability = probability_operand(probabilities, 1.f);
        const auto* v = reinterpret_cast<const ValueWords*>(values) + column;
        sum0 = accumulate_values(v[0], probability, sum0 * scale); sum1 = accumulate_values(v[16], probability, sum1 * scale);
        sum2 = accumulate_values(v[32], probability, sum2 * scale); sum3 = accumulate_values(v[48], probability, sum3 * scale);
        sum4 = accumulate_values(v[64], probability, sum4 * scale); sum5 = accumulate_values(v[80], probability, sum5 * scale);
        sum6 = accumulate_values(v[96], probability, sum6 * scale); sum7 = accumulate_values(v[112], probability, sum7 * scale);
        synchronize();
      }
      float total_mass = loom::vector::reduce::addf(mass, 0.f);
      total_mass += kernel::subgroup::shuffle_xor(total_mass, 16u, 32u).value;
      for (unsigned part = 0; part < 2; ++part) {
        if (part == band) {
          BFloat* row = attended + column * 384 + head * channels;
          publish(sum0, total_mass, row, 0, half); publish(sum1, total_mass, row, 16, half);
          publish(sum2, total_mass, row, 32, half); publish(sum3, total_mass, row, 48, half);
          publish(sum4, total_mass, row, 64, half); publish(sum5, total_mass, row, 80, half);
          publish(sum6, total_mass, row, 96, half); publish(sum7, total_mass, row, 112, half);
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

// Assemble the two shared-memory halves as native floating-point fragments.
// A split-K matrix instruction can then consume its half directly.
template <class Row, class Part>
LOOM_INLINE static Accumulator add_value_halves(HalfWords low, HalfWords high, Probability probability, Accumulator prior) {
  Row values = loom::vector::concat<0, Row>(__builtin_bit_cast(Part, low), __builtin_bit_cast(Part, high));
  return accumulate_values(__builtin_bit_cast(ValueWords, values), probability, prior);
}

LOOM_INLINE static Accumulator add_value_packet(const HalfWords* low, const HalfWords* high, unsigned index, Probability probability, Accumulator prior) {
  if (history::compact) return add_value_halves<ValueRow, ValueHalf>(low[index], high[index], probability, prior);
  return add_value_halves<Operand, Half>(low[index], high[index], probability, prior);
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
  LOOM_WORKGROUP HalfWords value_low[256], value_high[256];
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
        const auto* pages = inkling::history::page_map(origins, slot);
        const BFloat* head = cache + inkling::history::page_head(geometry, visit, h);
        unsigned pairs = after / 32;
        unsigned first_key = (pairs * range / ranges) * 32;
        unsigned end_key = (pairs * (range + 1) / ranges) * 32;
        for (unsigned key = first_key; key < end_key; key += 32) {
          if (thread < 256) {
            unsigned which = thread / 128, piece = thread % 128, packet = piece / 16, time = piece % 16;
            Size offset = inkling::history::page_word(geometry, pages[key / page_positions + which]);
            Operand keys = page_keys(head + offset, packet, time);
            ValueWords values = page_values(head + offset, piece, 1.f / prefix_probability_gain);
            unsigned skew = which * 128 + packet * 16 + (time + packet) % 16;
            key_low[skew] = loom::vector::slice<Half>(keys, 0u);
            key_high[skew] = loom::vector::slice<Half>(keys, 8u);
            // Consecutive lanes read consecutive 128-bit halves from each array.
            value_low[thread] = loom::vector::slice<HalfWords>(values, 0u);
            value_high[thread] = loom::vector::slice<HalfWords>(values, 8u);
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
              Probability probability = probability_operand(p, prefix_probability_gain);
              unsigned at = page * 128 + column;
              sum0 = add_value_packet(value_low, value_high, at, probability, sum0 * factor);
              sum1 = add_value_packet(value_low, value_high, at + 16, probability, sum1 * factor);
              sum2 = add_value_packet(value_low, value_high, at + 32, probability, sum2 * factor);
              sum3 = add_value_packet(value_low, value_high, at + 48, probability, sum3 * factor);
              sum4 = add_value_packet(value_low, value_high, at + 64, probability, sum4 * factor);
              sum5 = add_value_packet(value_low, value_high, at + 80, probability, sum5 * factor);
              sum6 = add_value_packet(value_low, value_high, at + 96, probability, sum6 * factor);
              sum7 = add_value_packet(value_low, value_high, at + 112, probability, sum7 * factor);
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
