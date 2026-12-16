// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <stdfloat>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using Index = loom::type::index;
using BFloat = std::bfloat16_t;
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr unsigned channels = 2304;
constexpr unsigned threads = 256;

static kernel::configuration feature_grid(Index rows, unsigned units) {
  unsigned count = static_cast<long long>(rows);
  unsigned limit = units * 8;
  return {{count < limit ? count : limit, 1, 1}, {threads, 1, 1}};
}

// All three attention layers and the Markov head read the same four target
// features. Each lane loads its channels once and keeps their four mixtures
// until the four RMS reductions complete. GGUF fuse weights are [consumer, tap].
// Transposing them puts all four consumer mixtures in one vector.
[[loom::kernel(feature_grid)]] void inkling_draft_context(const unsigned* epoch, const BFloat* input5, const BFloat* input23, const BFloat* input41, const BFloat* final_hidden, const Float4* fuse, const float* norm0, const float* norm1, const float* norm2, const float* norm_markov, BFloat* layer0, BFloat* layer1, BFloat* layer2, BFloat* markov) {
  Float4 alpha[4]{};
  [[loom::unroll]] for (unsigned role = 0; role < 4; ++role) {
    Float4 raw = fuse[role];
    float peak = loom::scalar::maxnumf(loom::scalar::maxnumf(raw[0], raw[1]), loom::scalar::maxnumf(raw[2], raw[3]));
    Float4 weights{};
    [[loom::unroll]] for (unsigned tap = 0; tap < 4; ++tap) {
      weights[tap] = approximate::expf(raw[tap] - peak);
    }
    float sum = weights[0] + weights[1] + weights[2] + weights[3];
    [[loom::unroll]] for (unsigned tap = 0; tap < 4; ++tap) {
      alpha[tap][role] = weights[tap] / sum;
    }
  }
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    Float4 mixed[channels / threads];
    Float4 sum{};
    [[loom::unroll]] for (unsigned i = 0; i < channels / threads; ++i) {
      unsigned at = row * channels + i * threads + lane;
      Float4 v = float(input5[at]) * alpha[0] + float(input23[at]) * alpha[1] + float(input41[at]) * alpha[2] + float(final_hidden[at]) * alpha[3];
      mixed[i] = v;
      sum += v * v;
    }
    Float4 total = kernel::workgroup::reduce::addf(sum);
    Float4 inv{};
    [[loom::unroll]] for (unsigned role = 0; role < 4; ++role) {
      inv[role] = approximate::rsqrtf(total[role] / float(channels) + 1.e-6f);
    }
    [[loom::unroll]] for (unsigned i = 0; i < channels / threads; ++i) {
      unsigned channel = i * threads + lane;
      unsigned at = row * channels + channel;
      Float4 v = mixed[i] * inv;
      layer0[at] = BFloat(v[0] * norm0[channel]);
      layer1[at] = BFloat(v[1] * norm1[channel]);
      layer2[at] = BFloat(v[2] * norm2[channel]);
      markov[at] = BFloat(v[3] * norm_markov[channel]);
    }
  }
}
