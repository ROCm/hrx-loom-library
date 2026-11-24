// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>
#include <stdfloat>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using BFloat = std::bfloat16_t;
using Packet = BFloat __attribute__((ext_vector_type(8)));
using Sums = float __attribute__((ext_vector_type(4)));
using Index = loom::type::index;
using Size = __SIZE_TYPE__;

constexpr unsigned proposals = 7;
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

  void store(unsigned* partial) const {
    partial[0] = __builtin_bit_cast(unsigned, best);
    partial[1] = word;
    partial[2] = __builtin_bit_cast(unsigned, second);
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
  float peak = kernel::workgroup::reduce::maxnumf(ranking.best);
  unsigned winner = kernel::workgroup::reduce::minui(ranking.best == peak ? ranking.word : words);
  float floor = kernel::workgroup::reduce::maxnumf(ranking.word == winner ? ranking.second : ranking.best);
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
LOOM_INLINE static void score_bounded(unsigned words, unsigned shards, unsigned first, unsigned stride, const BFloat* base, const BFloat* statistics, const Packet* weights, const Packet* state, const float* limits, unsigned* partial) {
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
    if (!lane) ranking.store(partial + Size(shard) * 3);
  }
}

// Multiple owners reuse each coefficient packet across up to four states.
// Sampling consumes all corrected logits in the original packed base row.
// That row has no subsequent base-score readers. Greedy rounds export just
// three words per shard. Combining the shards recovers both global leaders.
[[loom::kernel(score_grid)]] void inkling_draft_score(const unsigned* requests, const unsigned* depths, unsigned step, unsigned words, BFloat* base, const Packet* latents, const Packet* weights, const BFloat* statistics, unsigned* partial, const float* limits) {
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
          if (active[i]) ranks[i].store(partial + (Size(owner + i) * shards + shard) * 3);
        }
      }
    }
  }
}
