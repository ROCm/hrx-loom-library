// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <stdfloat>

namespace kernel = loom::kernel;
using BFloat = std::bfloat16_t;
using Index = loom::type::index;
using Size = __SIZE_TYPE__;

constexpr unsigned shards = 64;
constexpr unsigned threads = 128;

static kernel::configuration candidate_grid(Index rows, unsigned compute_units) {
  unsigned jobs = unsigned(static_cast<long long>(rows)) * shards;
  unsigned budget = compute_units * 8;
  return {{jobs < budget ? jobs : budget, 1, 1}, {threads, 1, 1}};
}

// Nominate one word per interleaved shard using the base score and bias.
// Rescoring these distinct words gives a lower bound on the global runner-up.
// The exact scorer also examines words outside this set whose upper bound
// reaches that floor. Equal nominees use the lowest token ID.
[[loom::kernel(candidate_grid)]] void inkling_draft_candidates(const unsigned* row_count, unsigned words, const BFloat* base, const BFloat* bias, unsigned* candidates) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned job = kernel::workgroup::id.x; job < row_count[0] * shards; job += unsigned(kernel::workgroup::count.x)) {
    unsigned row = job / shards;
    unsigned shard = job % shards;
    float best = -__builtin_inff();
    unsigned winner = words;
    for (unsigned word = shard * threads + lane; word < words; word += shards * threads) {
      float score = float(base[Size(row) * words + word]) + float(bias[word]);
      if (score > best || (score == best && word < winner)) {
        best = score;
        winner = word;
      }
    }
    float peak = kernel::workgroup::reduce::maxnumf(best);
    unsigned id = kernel::workgroup::reduce::minui(best == peak ? winner : words);
    if (!lane) candidates[job] = id;
  }
}
