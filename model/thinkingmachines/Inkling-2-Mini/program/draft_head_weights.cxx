// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>
#include <stdfloat>

namespace kernel = loom::kernel;
using BFloat = std::bfloat16_t;
using Index = loom::type::index;
using Size = __SIZE_TYPE__;

constexpr unsigned hidden_channels = 2304;
constexpr unsigned markov_rank = 256;
constexpr unsigned threads = 128;
constexpr unsigned q8_block_channels = 32;
constexpr unsigned q8_block_bytes = 34;

static kernel::configuration transpose_grid(unsigned compute_units) {
  return {{8 * compute_units, 1, 1}, {threads, 1, 1}};
}

// The checkpoint maps a recurrent vector to hidden channels. The weight
// contraction reads one contiguous hidden-channel row per rank coordinate.
[[loom::kernel(transpose_grid)]] void inkling_draft_fold_transpose(const BFloat* projection, BFloat* channels) {
  constexpr unsigned packets = markov_rank / threads;
  unsigned lane = kernel::workitem::id.x;
  for (unsigned packet = kernel::workgroup::id.x; packet < hidden_channels * packets; packet += unsigned(kernel::workgroup::count.x)) {
    unsigned channel = packet / packets;
    unsigned coordinate = (packet % packets) * threads + lane;
    channels[coordinate * hidden_channels + channel] = projection[channel * markov_rank + coordinate];
  }
}

static kernel::configuration bias_grid(Index words, unsigned compute_units) {
  unsigned rows = static_cast<long long>(words);
  unsigned groups = (rows + 3) / 4;
  unsigned budget = 8 * compute_units;
  return {{groups < budget ? groups : budget, 1, 1}, {4 * loom::target::subgroup::size(), 1, 1}};
}

LOOM_INLINE static float coefficient(const BFloat* row, unsigned channel) {
  return float(row[channel]);
}

LOOM_INLINE static float coefficient(const unsigned char* row, unsigned channel) {
  const unsigned char* block = row + channel / q8_block_channels * q8_block_bytes;
  float scale = float(*reinterpret_cast<const _Float16*>(block));
  float code = float(reinterpret_cast<const signed char*>(block + 2)[channel % q8_block_channels]);
  return code * scale;
}

// Each subgroup contracts one tokenizer-addressable word with the trained
// FP32 bias. The checkpoint format supplies its row stride and coefficient.
template <class Element>
LOOM_INLINE static void fold_bias(unsigned words, const Element* head, unsigned stride, const float* bias, BFloat* result) {
  unsigned lane = kernel::subgroup::lane_id();
  unsigned width = kernel::subgroup::size();
  unsigned first = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  for (unsigned word = first; word < words; word += 4 * unsigned(kernel::workgroup::count.x)) {
    const Element* row = head + Size(word) * stride;
    float sum = 0.f;
    for (unsigned channel = lane; channel < hidden_channels; channel += width) {
      sum += coefficient(row, channel) * bias[channel];
    }
    float projected = kernel::subgroup::reduce::addf(sum);
    if (!lane) result[word] = BFloat(projected);
  }
}

[[loom::kernel(bias_grid)]] void inkling_draft_fold_bias(unsigned words, const unsigned char* head, const float* bias, BFloat* result) {
  fold_bias(words, head, hidden_channels / q8_block_channels * q8_block_bytes, bias, result);
}

[[loom::kernel(bias_grid)]] void inkling_bf16_fold_bias(unsigned words, const BFloat* head, const float* bias, BFloat* result) {
  fold_bias(words, head, hidden_channels, bias, result);
}

// The first plane holds the learned biases. The second holds upper bounds
// on the Euclidean lengths of the published BF16 rows. A recurrent state
// can then bound its dot product with any word before fetching the row.
[[loom::kernel(bias_grid)]] void inkling_draft_word_norms(unsigned words, const BFloat* folded, BFloat* statistics) {
  using Packet = BFloat __attribute__((ext_vector_type(8)));
  using Sums = float __attribute__((ext_vector_type(4)));
  constexpr unsigned packets = markov_rank / 8;
  unsigned lane = kernel::subgroup::lane_id();
  unsigned width = kernel::subgroup::size();
  unsigned first = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  for (unsigned word = first; word < words; word += 4 * unsigned(kernel::workgroup::count.x)) {
    const Packet* row = reinterpret_cast<const Packet*>(folded) + Size(word) * packets;
    float sum = 0.f;
    for (unsigned packet = lane; packet < packets; packet += width) {
      Packet values = row[packet];
      Sums pairs = loom::vector::dot2f(values, values, Sums{});
      sum += loom::vector::reduce::addf(pairs, 0.f);
    }
    float length = loom::scalar::approximate::sqrtf(kernel::subgroup::reduce::addf(sum));
    // BF16 round-to-nearest alone can round down by almost 1/256.
    // The one-percent margin also covers the 256-term FP32 reduction.
    if (!lane) statistics[words + word] = BFloat(length * 1.01f + 1.e-5f);
  }
}
