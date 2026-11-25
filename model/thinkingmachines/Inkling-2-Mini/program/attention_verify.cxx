// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_page.h"
#include "attention_sharing.h"

#include <loomcxx/encoding.h>
#include <loomcxx/math.h>

namespace attention = inkling::attention;
namespace history = inkling::history;
namespace matrix = tensor::matrix::wave32;
namespace fragment = loom::vector::fragment;
namespace kernel = loom::kernel;
namespace approx = loom::scalar::approximate;
using matrix::Accumulator;
using BFloat = std::bfloat16_t;
using HalfOperand = matrix::BFloat16x8;
using Operand = matrix::BFloat16x16;
using attention::Partial;
using attention::ValueRow;
using Size = history::Size;
using Word64 = unsigned long long;

constexpr unsigned kv_heads = history::kv_heads;
constexpr unsigned head_channels = history::head_channels;
constexpr unsigned grouped_heads = 3;
constexpr unsigned query_heads = grouped_heads * kv_heads;
constexpr unsigned relative_channels = 16;
constexpr unsigned query_width = head_channels + relative_channels;
constexpr unsigned auxiliary_width = 88;
constexpr unsigned staged_width = 2 * kv_heads * head_channels;
constexpr unsigned page_tokens = history::page_positions;
constexpr unsigned threads = grouped_heads * 32;
constexpr float query_gain = 0.08838834765f;  // 1 / sqrt(128).
constexpr float probability_gain = 8.f;

LOOM_INLINE static unsigned minimum(unsigned a, unsigned b) { return a < b ? a : b; }

static kernel::configuration verify_grid(unsigned rows, unsigned longest, unsigned spans, unsigned units) {
  unsigned groups = attention::use_matrix_verification(rows, spans, longest) ? minimum(spans * attention::verification_shards(rows, longest) * kv_heads, units * 8) : 0;
  return {{groups, 1, 1}, {threads, 1, 1}};
}

// A wave's matrix columns are (verification row, query head) pairs. Each
// K/V page is consumed directly from its publication layout by those columns.
// In the compact specialization the prepared query follows the BF16 queries.
struct BFloatDot {
  using Input = Operand;
  using Sum = Accumulator;
  static LOOM_INLINE const Input* query(const BFloat* queries, unsigned rows, unsigned row_head) {
    return reinterpret_cast<const Operand*>(queries + Size(row_head) * query_width);
  }
  static LOOM_INLINE float scale(const BFloat* queries, unsigned rows, unsigned row_head) { return query_gain; }
  static LOOM_INLINE Input load(const Input* pointer) { return matrix::load_operand(pointer); }
  static LOOM_INLINE Sum product(Input left, Input right, Sum sum) { return matrix::multiply(left, right, sum); }
  static LOOM_INLINE Accumulator scores(Sum sum, const BFloat* page, unsigned half, float gain) { return sum * gain; }
  using Weights = Operand;
  static LOOM_INLINE Weights weights(Accumulator p) { return matrix::repack_rhs<Operand>(loom::convert<HalfOperand>(p)); }
  static LOOM_INLINE Weights remainder(Accumulator p) {
    return weights(p - loom::convert<Accumulator>(loom::convert<HalfOperand>(p)));
  }
  static LOOM_INLINE Accumulator accumulate(const BFloat* base, unsigned channel, Weights p, Weights r, Accumulator sum) {
    const auto& page = *reinterpret_cast<const history::BFloatPageHead*>(base);
    Operand v = matrix::load_operand(reinterpret_cast<const Operand*>(page.values[channel]));
    return matrix::multiply(v, r, matrix::multiply(v, p, sum));
  }
};

using Codes = attention::KeyPacket;
using HalfCodes = signed char __attribute__((ext_vector_type(8)));
using Dot = int __attribute__((ext_vector_type(8)));
using attention::ValueHalf;

// A signed byte matrix needs an explicit signed operand schema on targets
// whose integer vector types carry only their bit width.
struct IntegerOperand {
  // Interpretation of each lane's payload.
  loom::encoding::numeric_format element_format;
  // Signed byte elements contributed by this lane.
  unsigned payload_elements;
  // 32-bit registers holding the byte payload.
  unsigned payload_registers;
};

template <IntegerOperand Parameters>
[[loom::op("encoding.define", "encoding.operand")]]
loom::type::encoding<loom::encoding::role::schema> integer_operand();

struct MatrixOperand {
  // Signed matrix operand interpretation attached to the fragment.
  loom::type::encoding<loom::encoding::role::schema> schema;
};

template <class Input>
LOOM_INLINE static Dot signed_product(Input left, Input right, Dot sum) {
  constexpr fragment::shape<unsigned, unsigned> tile{16, 16};
  constexpr IntegerOperand format{loom::encoding::numeric_format::i8, sizeof(Input), sizeof(Input) / 4};
  MatrixOperand representation{integer_operand<format>()};
  return loom::vector::mma(fragment::attach<fragment::role::lhs>(left, tile, representation),
                           fragment::attach<fragment::role::rhs>(right, tile, representation),
                           fragment::attach<fragment::role::init>(sum, tile));
}

struct CompactDot {
  using Input = Codes;
  using Sum = Dot;
  static LOOM_INLINE const BFloat* payload(const BFloat* queries, unsigned rows) { return queries + Size(rows) * query_heads * query_width; }
  static LOOM_INLINE const Input* query(const BFloat* queries, unsigned rows, unsigned row_head) {
    return reinterpret_cast<const Input*>(payload(queries, rows)) + Size(row_head) * 8;
  }
  static LOOM_INLINE float scale(const BFloat* queries, unsigned rows, unsigned row_head) {
    const BFloat* scales = payload(queries, rows) + Size(rows) * query_heads * (head_channels / 2);
    return float(scales[row_head]) * query_gain;
  }
  static LOOM_INLINE Input load(const Input* pointer) {
    if (matrix::split_k()) {
      HalfCodes half = reinterpret_cast<const HalfCodes*>(pointer)[kernel::subgroup::lane_id() / 16];
      return loom::vector::concat<0, Input>(half, half);
    }
    return *pointer;
  }
  static LOOM_INLINE Sum product(Input left, Input right, Sum sum) {
    if (matrix::split_k()) return signed_product(loom::vector::slice<HalfCodes>(left, 0u), loom::vector::slice<HalfCodes>(right, 0u), sum);
    return signed_product(left, right, sum);
  }
  static LOOM_INLINE Accumulator scores(Sum sum, const BFloat* base, unsigned half, float gain) {
    const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
    if (matrix::row_stride() == 1) {
      // Contiguous result rows consume a whole half of this scale vector.
      ValueHalf scales = reinterpret_cast<const ValueHalf*>(page.key_scales)[half];
      return loom::convert<Accumulator>(sum) * loom::convert<Accumulator>(scales) * gain;
    }
    Accumulator scores{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) scores[i] = float(sum[i]) * float(page.key_scales[matrix::row(0, half, i)]) * gain;
    return scores;
  }
  using Weights = ValueRow;
  static LOOM_INLINE Weights weights(Accumulator p) { return matrix::repack_rhs<ValueRow>(loom::convert<ValueHalf>(p * probability_gain)); }
  static LOOM_INLINE Weights remainder(Accumulator p) {
    Accumulator scaled = p * probability_gain;
    return matrix::repack_rhs<ValueRow>(loom::convert<ValueHalf>(scaled - loom::convert<Accumulator>(loom::convert<ValueHalf>(scaled))));
  }
  static LOOM_INLINE Accumulator accumulate(const BFloat* base, unsigned channel, Weights p, Weights r, Accumulator sum) {
    const auto& page = *reinterpret_cast<const history::CompactPageHead*>(base);
    if (matrix::split_k()) {
      auto pair = reinterpret_cast<const attention::ValueHalfPacket*>(page.values[channel]);
      ValueHalf v = attention::decode_half_values(pair[kernel::subgroup::lane_id() / 16], 1.f / probability_gain);
      return matrix::multiply_native(v, loom::vector::slice<ValueHalf>(r, 0u), matrix::multiply_native(v, loom::vector::slice<ValueHalf>(p, 0u), sum));
    }
    auto codes = *reinterpret_cast<const attention::ValuePacket*>(page.values[channel]);
    ValueRow values = attention::decode_values(codes, 1.f / probability_gain);
    return matrix::multiply_native(values, r, matrix::multiply_native(values, p, sum));
  }
};

template <class Format>
LOOM_INLINE static void distant_pages(unsigned rows, unsigned head, unsigned first, unsigned length, unsigned begin, unsigned end, unsigned splits, unsigned shard,
                                      HistoryGeometry geometry, const unsigned* pages, const BFloat* plane, const BFloat* queries, const BFloat* aux, Partial* partials) {
  unsigned lane = kernel::subgroup::lane_id(), half = lane / 16, column = lane % 16;
  unsigned wave_first = kernel::subgroup::id() * 16, pair = wave_first + column, active = length * grouped_heads;
  if (wave_first >= active) return;
  unsigned elected = pair < active ? pair : 0;
  unsigned row = first + elected / grouped_heads, qh = head * grouped_heads + elected % grouped_heads, row_head = row * query_heads + qh;
  const auto* query = Format::query(queries, rows, row_head);
  auto q0 = Format::load(query), q1 = Format::load(query + 1), q2 = Format::load(query + 2), q3 = Format::load(query + 3);
  auto q4 = Format::load(query + 4), q5 = Format::load(query + 5), q6 = Format::load(query + 6), q7 = Format::load(query + 7);
  float gain = Format::scale(queries, rows, row_head);
  float peak = float(aux[row * auxiliary_width + qh]);
  Accumulator mass{}, s0{}, s1{}, s2{}, s3{}, s4{}, s5{}, s6{}, s7{};
  mass[0] = half == 0 && shard == 0 ? 1.f : 0.f;
  for (unsigned position = begin; position < end; position += page_tokens) {
    const BFloat* page = plane + history::page_word(geometry, pages[position / page_tokens]);
    const auto* k = reinterpret_cast<const typename Format::Input*>(page) + column;
    typename Format::Sum dot{};
    dot = Format::product(Format::load(k), q0, dot);
    dot = Format::product(Format::load(k + 16), q1, dot);
    dot = Format::product(Format::load(k + 32), q2, dot);
    dot = Format::product(Format::load(k + 48), q3, dot);
    dot = Format::product(Format::load(k + 64), q4, dot);
    dot = Format::product(Format::load(k + 80), q5, dot);
    dot = Format::product(Format::load(k + 96), q6, dot);
    dot = Format::product(Format::load(k + 112), q7, dot);
    Accumulator scores = Format::scores(dot, page, half, gain);
    float next = loom::vector::reduce::maxnumf(scores, peak);
    next = loom::scalar::maxnumf(next, kernel::subgroup::shuffle_xor(next, 16u, 32u).value);
    float scale = approx::expf(peak - next);
    peak = next;
    Accumulator p{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) p[i] = approx::expf(scores[i] - next);
    mass = mass * scale + p;
    auto primary = Format::weights(p), residual = Format::remainder(p);
    s0 = Format::accumulate(page, column, primary, residual, s0 * scale); s1 = Format::accumulate(page, 16 + column, primary, residual, s1 * scale);
    s2 = Format::accumulate(page, 32 + column, primary, residual, s2 * scale); s3 = Format::accumulate(page, 48 + column, primary, residual, s3 * scale);
    s4 = Format::accumulate(page, 64 + column, primary, residual, s4 * scale); s5 = Format::accumulate(page, 80 + column, primary, residual, s5 * scale);
    s6 = Format::accumulate(page, 96 + column, primary, residual, s6 * scale); s7 = Format::accumulate(page, 112 + column, primary, residual, s7 * scale);
  }
  float half_mass = loom::vector::reduce::addf(mass, 0.f);
  float total = half_mass + kernel::subgroup::shuffle_xor(half_mass, 16u, 32u).value;
  if (pair < active) {
    Partial& out = partials[Size(row_head) * splits + shard];
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
      unsigned c = matrix::row(0, half, i);
      out.values[c] = s0[i]; out.values[16 + c] = s1[i]; out.values[32 + c] = s2[i]; out.values[48 + c] = s3[i];
      out.values[64 + c] = s4[i]; out.values[80 + c] = s5[i]; out.values[96 + c] = s6[i]; out.values[112 + c] = s7[i];
    }
    if (half == 0) { out.peak = peak; out.mass = total; }
  }
}

LOOM_INLINE static void synchronize() {
  kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>();
}

LOOM_INLINE static Operand key_operand(const HalfOperand* low, const HalfOperand* high, unsigned packet, unsigned column) {
  unsigned at = packet * 16 + (column + packet) % 16;
  return loom::vector::concat<0, Operand>(low[at], high[at]);
}

LOOM_INLINE static Accumulator weighted(Operand high, Operand low, Operand value, Accumulator prior) {
  return matrix::multiply(low, value, matrix::multiply(high, value, prior));
}

// Near the verification boundary a page can contain both committed and staged
// K/V. The three waves stage it once together. Each wave then follows one query
// head, applying the causal mask and the learned 1,024-position relative bias.
LOOM_INLINE static void near_pages(unsigned head, unsigned first, unsigned position, unsigned length, unsigned start, unsigned packet_first, unsigned begin, unsigned end,
                                   unsigned splits, unsigned shard, HistoryGeometry geometry, const unsigned* pages, const BFloat* plane, const BFloat* queries,
                                   const BFloat* aux, const BFloat* staged, const float* relative, Partial* partials,
                                   HalfOperand* key_low, HalfOperand* key_high, BFloat* value_columns, Operand* bias_low, Operand* bias_high, Operand* held_query) {
  unsigned thread = kernel::workitem::id.x, wave = kernel::subgroup::id(), lane = kernel::subgroup::lane_id(), half = lane / 16, column = lane % 16;
  unsigned qh = head * grouped_heads + wave, qrow = first + minimum(column, length - 1);
  const Operand* query = reinterpret_cast<const Operand*>(queries + (Size(qrow) * query_heads + qh) * query_width);
  if (lane < 16) held_query[wave * 16 + column] = query[0];
  Operand q1 = matrix::load_operand(query + 1), q2 = matrix::load_operand(query + 2), q3 = matrix::load_operand(query + 3);
  Operand q4 = matrix::load_operand(query + 4), q5 = matrix::load_operand(query + 5), q6 = matrix::load_operand(query + 6), q7 = matrix::load_operand(query + 7);
  Operand rel = matrix::load_operand(query + 8);
  Accumulator peak{}, mass{}, s0{}, s1{}, s2{}, s3{}, s4{}, s5{}, s6{}, s7{};
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
    unsigned row = first + minimum(matrix::row(0, half, i), length - 1);
    peak[i] = float(aux[row * auxiliary_width + qh]);
    mass[i] = column == 0 && shard == 0 ? 1.f : 0.f;
  }
  unsigned relative_begin = position + 1 - minimum(position + 1, attention::bias_window);
  for (unsigned key = begin; key < end; key += page_tokens) {
    const BFloat* retained = plane;
    if (key < start) retained += history::page_word(geometry, pages[key / page_tokens]);
    if (key + page_tokens <= start) {
      for (unsigned i = thread; i < head_channels; i += threads) {
        unsigned packet = i / 16, time = i % 16, at = packet * 16 + (time + packet) % 16;
        Operand k = attention::page_keys(retained, packet, time);
        key_low[at] = loom::vector::slice<HalfOperand>(k, 0u);
        key_high[at] = loom::vector::slice<HalfOperand>(k, 8u);
        auto bits = attention::page_values(retained, i, 1.f);
        reinterpret_cast<Operand*>(value_columns)[i] = history::compact ? loom::convert<Operand>(__builtin_bit_cast(ValueRow, bits)) : __builtin_bit_cast(Operand, bits);
      }
    } else {
      for (unsigned i = thread; i < head_channels; i += threads) {
        unsigned time = i / 8, packet = i % 8, visible = minimum(key + time, position + length - 1);
        Operand k{}, v{};
        if (visible < start) {
          k = attention::page_keys(retained, packet, visible % page_tokens);
          v = attention::tail_values(retained, packet, visible % page_tokens);
        } else {
          const BFloat* token = staged + Size(packet_first + (visible - start)) * staged_width + head * head_channels;
          k = reinterpret_cast<const Operand*>(token)[packet];
          v = reinterpret_cast<const Operand*>(token + kv_heads * head_channels)[packet];
        }
        unsigned at = packet * 16 + (time + packet) % 16;
        key_low[at] = loom::vector::slice<HalfOperand>(k, 0u);
        key_high[at] = loom::vector::slice<HalfOperand>(k, 8u);
        [[loom::unroll]] for (unsigned i = 0; i < 16; ++i) value_columns[(packet * 16 + i) * 16 + time] = v[i];
      }
    }
    bool has_bias = key + page_tokens - 1 >= relative_begin;
    if (has_bias && thread < 32) {
      unsigned distance = position - key - 15u + thread;
      attention::Float16 weights{};
      if (distance < attention::bias_window) weights = *reinterpret_cast<const attention::Float16*>(relative + distance * relative_channels);
      Operand high = loom::convert<Operand>(weights);
      bias_high[thread] = high;
      bias_low[thread] = loom::convert<Operand>(weights - loom::convert<attention::Float16>(high));
    }
    synchronize();
    Accumulator dots = matrix::multiply(matrix::load_operand(held_query + wave * 16 + column), key_operand(key_low, key_high, 0, column), {});
    dots = matrix::multiply(q1, key_operand(key_low, key_high, 1, column), dots);
    dots = matrix::multiply(q2, key_operand(key_low, key_high, 2, column), dots);
    dots = matrix::multiply(q3, key_operand(key_low, key_high, 3, column), dots);
    dots = matrix::multiply(q4, key_operand(key_low, key_high, 4, column), dots);
    dots = matrix::multiply(q5, key_operand(key_low, key_high, 5, column), dots);
    dots = matrix::multiply(q6, key_operand(key_low, key_high, 6, column), dots);
    dots = matrix::multiply(q7, key_operand(key_low, key_high, 7, column), dots);
    Accumulator bias{};
    if (has_bias) {
      Accumulator left = matrix::multiply(rel, bias_high[column], matrix::multiply(rel, bias_low[column], {}));
      Accumulator right = matrix::multiply(rel, bias_high[16 + column], matrix::multiply(rel, bias_low[16 + column], {}));
      [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
        unsigned diagonal = 15 + matrix::row(0, half, i) - column;
        float lo = kernel::subgroup::shuffle_index(left[i], diagonal % 16, 16u).value;
        float hi = kernel::subgroup::shuffle_index(right[i], diagonal % 16, 16u).value;
        bias[i] = diagonal < 16 ? lo : hi;
      }
    }
    Accumulator scores{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
      unsigned row = matrix::row(0, half, i);
      scores[i] = row < length && key + column <= position + row ? dots[i] * query_gain + bias[i] : -loom::infinity();
    }
    Accumulator next = loom::vector::maxnumf(peak, scores);
    [[loom::unroll]] for (unsigned bit = 0; bit < 4; ++bit) next = loom::vector::maxnumf(next, kernel::subgroup::shuffle_xor(next, 1u << bit, 16u).value);
    Accumulator scale{}, p{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
      scale[i] = approx::expf(peak[i] - next[i]);
      p[i] = approx::expf(scores[i] - next[i]);
    }
    peak = next;
    mass = mass * scale + p;
    Operand high = matrix::repack_lhs(p);
    Operand low = matrix::repack_lhs(p - loom::convert<Accumulator>(loom::convert<HalfOperand>(p)));
    const Operand* v = reinterpret_cast<const Operand*>(value_columns) + column;
    s0 = weighted(high, low, v[0], s0 * scale); s1 = weighted(high, low, v[16], s1 * scale);
    s2 = weighted(high, low, v[32], s2 * scale); s3 = weighted(high, low, v[48], s3 * scale);
    s4 = weighted(high, low, v[64], s4 * scale); s5 = weighted(high, low, v[80], s5 * scale);
    s6 = weighted(high, low, v[96], s6 * scale); s7 = weighted(high, low, v[112], s7 * scale);
    synchronize();
  }
  [[loom::unroll]] for (unsigned bit = 0; bit < 4; ++bit) mass += kernel::subgroup::shuffle_xor(mass, 1u << bit, 16u).value;
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
    unsigned row = matrix::row(0, half, i);
    if (row < length) {
      Partial& out = partials[(Size(first + row) * query_heads + qh) * splits + shard];
      out.values[column] = s0[i]; out.values[16 + column] = s1[i]; out.values[32 + column] = s2[i]; out.values[48 + column] = s3[i];
      out.values[64 + column] = s4[i]; out.values[80 + column] = s5[i]; out.values[96 + column] = s6[i]; out.values[112 + column] = s7[i];
      if (column == 0) { out.peak = peak[i]; out.mass = mass[i]; }
    }
  }
}

[[loom::kernel(verify_grid)]] void inkling_attention_verify(unsigned visit, const Word64* origins, const unsigned* epoch, const unsigned* coords, const attention::SharedHistory* plan,
                                                           const BFloat* queries, const BFloat* aux, const BFloat* staged, const BFloat* cache, const float* relative, Partial* partials) {
  LOOM_WORKGROUP HalfOperand key_low[8 * 16];
  LOOM_WORKGROUP HalfOperand key_high[8 * 16];
  LOOM_WORKGROUP BFloat value_columns[head_channels * 16];
  LOOM_WORKGROUP Operand bias_low[32];
  LOOM_WORKGROUP Operand bias_high[32];
  LOOM_WORKGROUP Operand held_query[grouped_heads * 16];
  unsigned rows = epoch[0], longest = epoch[1], spans = epoch[2], splits = attention::verification_shards(rows, longest);
  bool share = attention::can_share(spans, longest);
  unsigned shared_pages = share ? plan->pages : 0, shared_splits = share ? plan->verification_shards : 0, private_splits = splits - shared_splits;
  unsigned shared_work = ((rows + 15) / 16) * kv_heads * shared_splits;
  unsigned work = shared_work + spans * kv_heads * private_splits;
  HistoryGeometry geometry = inkling_target_kv_geometry();
  for (unsigned task = kernel::workgroup::id.x; task < work; task += unsigned(kernel::workgroup::count.x)) {
    bool common = task < shared_work;
    unsigned head, part, shard, slot, start, packet_first, row_end;
    if (common) {
      // A common prefix belongs to every request, so one tile can span owners.
      head = task % kv_heads;
      part = (task / kv_heads) % shared_splits; shard = part;
      packet_first = (task / kv_heads / shared_splits) * 16;
      row_end = minimum(packet_first + 16, rows);
      slot = coords[packet_first * 4]; start = coords[packet_first * 4 + 1];
    } else {
      unsigned local = task - shared_work, owner = local % spans;
      head = (local / spans) % kv_heads;
      part = local / spans / kv_heads; shard = shared_splits + part;
      const unsigned* span = epoch + 10 + 18 * owner;
      slot = span[3]; start = span[1]; packet_first = span[4]; row_end = packet_first + span[0];
    }
    unsigned base_page = common ? 0 : shared_pages, division = common ? shared_splits : private_splits;
    const unsigned* pages = history::page_map(origins, slot);
    const BFloat* plane = cache + history::page_head(geometry, visit, head);
    for (unsigned first = packet_first; first < row_end; first += 16) {
      unsigned position = start + (first - packet_first), length = minimum(row_end - first, 16u), end = position + length;
      unsigned tiles = common ? shared_pages : (end + 15) / 16 - base_page;
      unsigned per_shard = tiles / division, remainder = tiles % division;
      unsigned begin = (base_page + part * per_shard + minimum(part, remainder)) * page_tokens;
      unsigned limit = minimum(end, begin + (per_shard + unsigned(part < remainder)) * page_tokens);
      unsigned relative_begin = position + 1 - minimum(position + 1, attention::bias_window);
      if (begin < limit && limit <= minimum(start, relative_begin)) {
        if (history::compact) distant_pages<CompactDot>(rows, head, first, length, begin, limit, splits, shard, geometry, pages, plane, queries, aux, partials);
        else distant_pages<BFloatDot>(rows, head, first, length, begin, limit, splits, shard, geometry, pages, plane, queries, aux, partials);
      } else {
        near_pages(head, first, position, length, start, packet_first, begin, limit, splits, shard, geometry, pages, plane, queries, aux, staged, relative, partials,
                   key_low, key_high, value_columns, bias_low, bias_high, held_query);
      }
    }
  }
}
