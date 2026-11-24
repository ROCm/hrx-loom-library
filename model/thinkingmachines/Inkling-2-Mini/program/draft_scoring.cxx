// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>
#include <stdfloat>
#include "draft_proposal.h"
#include "epoch.h"

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using BFloat = std::bfloat16_t;
using Packet = BFloat __attribute__((ext_vector_type(8)));
using Sums = float __attribute__((ext_vector_type(4)));
using Index = loom::type::index;
using Size = __SIZE_TYPE__;

using inkling::draft::proposals;
using inkling::draft::Selection;
using inkling::draft::vocabulary;
constexpr unsigned packets = 256 / 8;
constexpr unsigned nominees = 64;
constexpr unsigned shard_words = 128;

struct Ranking {
  // Highest corrected logit in this shard.
  float best;
  // Lowest vocabulary ID attaining the highest logit.
  unsigned word;
  // Highest logit of a different word, including ties with the winner.
  float second;

  void consider(float score, unsigned id) {
    if (score > best || (score == best && id < word)) {
      second = best;
      best = score;
      word = id;
    } else if (score > second) {
      second = score;
    }
  }

  void combine(Ranking shard) {
    if (shard.best > best || (shard.best == best && shard.word < word)) {
      second = loom::scalar::maxnumf(best, shard.second);
      best = shard.best;
      word = shard.word;
    } else {
      second = loom::scalar::maxnumf(second, shard.best);
    }
  }

  LOOM_INLINE Ranking across_workgroup(unsigned words) const {
    float peak = kernel::workgroup::reduce::maxnumf(best);
    unsigned winner = kernel::workgroup::reduce::minui(best == peak ? word : words);
    float runner = kernel::workgroup::reduce::maxnumf(word == winner ? second : best);
    return {peak, winner, runner};
  }
};

LOOM_INLINE static float packet_dot(Packet a, Packet b) {
  return loom::vector::reduce::addf(loom::vector::dot2f(a, b, Sums{}), 0.f);
}

// Both passes use the checkpoint's BF16 publication points. Applying the
// monotone soft cap to an upper bound gives a bound in the same score space.
LOOM_INLINE static float corrected(float base, float bias, float dot) {
  float correction = float(BFloat(bias + dot));
  float score = float(BFloat(base + correction));
  return float(BFloat(approximate::tanhf(score / 30.f) * 30.f));
}

LOOM_INLINE static float word_score(unsigned word, const BFloat* base, const BFloat* bias, const Packet* weights, const Packet* state) {
  float sum = 0.f;
  for (unsigned i = kernel::subgroup::lane_id(); i < packets; i += unsigned(kernel::subgroup::size())) {
    sum += packet_dot(weights[Size(word) * packets + i], state[i]);
  }
  return corrected(float(base[word]), float(bias[word]), kernel::subgroup::reduce::addf(sum));
}

static kernel::configuration floor_grid(Index owner) {
  return {{unsigned(static_cast<long long>(owner)), 1, 1}, {128, 1, 1}};
}

// A single greedy owner supplies 64 disjoint nominations. A short vocabulary
// has empty shards whose sentinel equals words. Two real nominees suffice to
// bound the global runner-up. With fewer, the negative infinity floor keeps
// every word eligible.
[[loom::kernel(floor_grid)]] void inkling_draft_floor(const unsigned* depths, unsigned step, unsigned words, const unsigned* candidates, const BFloat* base, const BFloat* statistics, const Packet* weights, const Packet* latents, float* limits) {
  if (step >= depths[0]) return;
  Size row = depths[1] + step;
  const Packet* state = latents + Size(step) * packets;
  Ranking ranking{-__builtin_inff(), words, -__builtin_inff()};
  for (unsigned i = kernel::subgroup::id(); i < nominees; i += unsigned(kernel::subgroup::count())) {
    unsigned word = candidates[row * nominees + i];
    if (word < words) ranking.consider(word_score(word, base + row * words, statistics, weights, state), word);
  }
  float floor = ranking.across_workgroup(words).second;
  float square = 0.f;
  for (unsigned i = kernel::subgroup::lane_id(); i < packets; i += unsigned(kernel::subgroup::size())) {
    square += packet_dot(state[i], state[i]);
  }
  float length = approximate::sqrtf(kernel::subgroup::reduce::addf(square));
  if (!kernel::workitem::id.x) {
    limits[0] = floor;
    // Cover the rounding of the state length and its FP32 contraction.
    limits[1] = length * 1.001f + 1.e-5f;
  }
}

static kernel::configuration score_grid(Index owners, unsigned compute_units) {
  return {{owners > Index{0} ? compute_units * 8 : 0, 1, 1}, {4 * loom::target::subgroup::size(), 1, 1}};
}

// In a greedy single-owner round a subgroup first reads 32 or 64 adjacent
// base scores and row norms. Only words capable of reaching the runner-up
// need their complete rank-256 coefficient row.
LOOM_INLINE static void score_bounded(unsigned words, unsigned shards, unsigned first, unsigned stride, const BFloat* base, const BFloat* statistics, const Packet* weights, const Packet* state, const float* limits, Ranking* partial) {
  unsigned lane = kernel::subgroup::lane_id();
  unsigned width = kernel::subgroup::size();
  for (unsigned shard = first; shard < shards; shard += stride) {
    Ranking ranking{-__builtin_inff(), words, -__builtin_inff()};
    for (unsigned offset = 0; offset < shard_words; offset += width) {
      unsigned begin = shard * shard_words + offset;
      unsigned word = begin + lane;
      bool eligible = false;
      if (word < words) {
        float radius = limits[1] * float(statistics[words + word]);
        // One BF16 ulp over the soft cap's whole output interval [-30, 30].
        eligible = corrected(float(base[word]), float(statistics[word]), radius) + 0.125f >= limits[0];
      }
      unsigned long long mask = kernel::subgroup::vote::ballot(eligible);
      while (mask) {
        unsigned id = begin + unsigned(loom::scalar::cttzi(mask));
        ranking.consider(word_score(id, base, statistics, weights, state), id);
        mask &= mask - 1;
      }
    }
    if (!lane) partial[shard] = ranking;
  }
}

// Multiple owners reuse each coefficient packet across up to four states.
// Sampling consumes all corrected logits in the original packed base row.
// That row has no subsequent base-score readers. Greedy rounds export just
// three words per shard. Combining the shards recovers both global leaders.
[[loom::kernel(score_grid)]] void inkling_draft_score(const unsigned* requests, const unsigned* depths, unsigned step, unsigned words, BFloat* base, const Packet* latents, const Packet* weights, const BFloat* statistics, Ranking* partial, const float* limits) {
  unsigned owners = requests[0];
  unsigned sampling_span_count = requests[2];
  unsigned lane = kernel::subgroup::lane_id();
  unsigned width = kernel::subgroup::size();
  unsigned first = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = 4 * unsigned(kernel::workgroup::count.x);
  unsigned shards = words / shard_words + unsigned(words % shard_words != 0);
  if (owners == 1 && !sampling_span_count) {
    if (step < depths[0]) {
      score_bounded(words, shards, first, stride, base + Size(depths[1] + step) * words, statistics, weights, latents + Size(step) * packets, limits, partial);
    }
    return;
  }
  for (unsigned owner = 0; owner < owners; owner += 4) {
    bool active[4]{};
    Packet state[4]{};
    Size origins[4]{};
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
      active[i] = owner + i < owners && step < depths[owner + i];
      if (active[i]) {
        origins[i] = Size(depths[owners + owner + i] + step) * words;
        if (lane < packets) state[i] = latents[(Size(owner + i) * proposals + step) * packets + lane];
      }
    }
    if (!(active[0] || active[1] || active[2] || active[3])) continue;
    for (unsigned shard = first; shard < shards; shard += stride) {
      Ranking ranks[4];
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) ranks[i] = {-__builtin_inff(), words, -__builtin_inff()};
      for (unsigned word = shard; word < words; word += shards) {
        const Packet* row = weights + Size(word) * packets;
        Packet weight = lane < packets ? row[lane] : Packet{};
        float sums[4]{};
        [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
          if (active[i]) sums[i] = packet_dot(weight, state[i]);
        }
        for (unsigned p = lane + width; p < packets; p += width) {
          Packet tail = row[p];
          [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
            if (active[i]) sums[i] += packet_dot(tail, latents[(Size(owner + i) * proposals + step) * packets + p]);
          }
        }
        [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
          if (active[i]) {
            float dot = kernel::subgroup::reduce::addf(sums[i]);
            if (!lane) {
              float score = corrected(float(base[origins[i] + word]), float(statistics[word]), dot);
              ranks[i].consider(score, word);
              if (sampling_span_count) base[origins[i] + word] = BFloat(score);
            }
          }
        }
      }
      if (!lane) {
        [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
          if (active[i]) partial[Size(owner + i) * shards + shard] = ranks[i];
        }
      }
    }
  }
}

// Conditional acceptance for this trained head, measured on prefixes through
// the first rejected word. A wider margin gives a more reliable proposal.
LOOM_INLINE static float acceptance(float gap) {
  if (gap < 1.f) return .31f;
  if (gap < 2.f) return .48f;
  if (gap < 4.f) return .73f;
  if (gap < 8.f) return .94f;
  return .996f;
}

// Compare marginal expected tokens per unit of verification time against
// the rate already paid for. The curves estimate time for the whole packet.
LOOM_INLINE static bool stop_before(unsigned spans, unsigned step, float gain, float expected) {
  float width = float(step + 1);
  if (spans == 1) {
    float root = approximate::sqrtf(width);
    float spent = 7.6f + 15.8f * root + 5.27f + .78f * float(step);
    float added = 15.8f / (approximate::sqrtf(width + 1.f) + root);
    return gain * spent <= expected * added;
  }
  // Every decoding session keeps its first guess in a shared verifier packet.
  if (step == 0) return false;
  float rows = width * float(spans);
  float root = approximate::sqrtf(rows);
  float spent = 21.f * root + 19.f;
  float added = 21.f / (approximate::sqrtf(rows + 1.f) + root);
  return gain * spent <= (expected * float(spans)) * added;
}

static kernel::configuration select_grid(Index owners, unsigned compute_units) {
  unsigned count = unsigned(static_cast<long long>(owners));
  unsigned capacity = compute_units * 8;
  return {{count < capacity ? count : capacity, 1, 1}, {128, 1, 1}};
}

[[loom::kernel(select_grid)]] void inkling_draft_select(unsigned* depths, unsigned step, const Ranking* partial, Selection* selections, const inkling::Epoch* epoch) {
  constexpr unsigned shards = (vocabulary + shard_words - 1) / shard_words;
  unsigned owners = epoch->draft_owners, spans = epoch->spans;
  unsigned lane = kernel::workitem::id.x, stride = kernel::workgroup::count.x;
  for (unsigned owner = kernel::workgroup::id.x; owner < owners; owner += stride) {
    if (step >= depths[owner]) continue;
    Ranking ranking{-__builtin_inff(), vocabulary, -__builtin_inff()};
    for (unsigned i = lane; i < shards; i += 128) ranking.combine(partial[Size(owner) * shards + i]);
    if (owner >= stride) kernel::workgroup::barrier();
    Ranking result = ranking.across_workgroup(vocabulary);
    if (!lane) {
      Selection& selection = selections[owner];
      selection.tokens[step] = result.word;
      // A prompt can contribute several fixed rows. Then the VM's budget
      // already accounts for that mix and governs verification depth.
      if (spans == 1 || epoch->rows - epoch->draft_rows == spans) {
        float gain = (step ? selection.survival : 1.f) * acceptance(result.best - result.second);
        float expected = step ? selection.expected : 1.f;
        if (stop_before(spans, step, gain, expected)) depths[owner] = step;
        selection.survival = gain;
        selection.expected = expected + gain;
      }
    }
  }
}
