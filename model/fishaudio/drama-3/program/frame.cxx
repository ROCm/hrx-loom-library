// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include "cohort.h"
#include <stdfloat>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/vector.h>

namespace batch = fish::batch;
namespace k = loom::kernel;
namespace m = loom::scalar;

namespace {
constexpr unsigned hidden = 2048;
constexpr unsigned books = 10;
constexpr unsigned vocab = 4096;
constexpr unsigned speech_start = 248099;
constexpr unsigned threads = 64;
constexpr unsigned rms_threads = 128;

[[loom::inline]] unsigned channel() {
  return k::workgroup::id.x * threads + k::workitem::id.x;
}

[[loom::inline, loom::fastmath]] float inverse_rms(float lane_square_sum) {
  return m::approximate::rsqrtf(k::workgroup::reduce::addf(lane_square_sum) / float(hidden) + 1.0e-6f);
}

// The checkpoint stores gamma minus one. Each workgroup owns a row or half-row.
// Lanes read neighboring channels and retain their values across the reduction.
// The learned scale and writable activation have distinct bindings, so gain
// loads can overlap the reduction and output stores.
template<class Read>
[[loom::inline, loom::fastmath]] void normalize_row(const std::bfloat16_t* scale, float* output, Read read) {
  constexpr unsigned channels_per_lane = hidden / threads;
  unsigned lane = k::workitem::id.x;
  float values[channels_per_lane];
  float square = 0.0f;
  [[loom::unroll]] for (unsigned i = 0; i < channels_per_lane; ++i) {
    float x = read(lane + i * threads);
    values[i] = x;
    square += x * x;
  }
  float inverse = inverse_rms(square);
  [[loom::unroll]] for (unsigned i = 0; i < channels_per_lane; ++i) {
    unsigned d = lane + i * threads;
    output[d] = values[i] * inverse * (1.0f + float(scale[d]));
  }
}
}
#define FISH_KERNEL(grid) extern "C" [[loom::kernel(fish::grid), loom::fastmath]]

// Prompt rows contain the tokenizer ID and all ten acoustic labels. The
// backbone hears book one immediately. The acoustic tower receives books two
// through nine as a side input only on its first shared layer. The resident
// acoustic table starts at book one; the semantic embedding comes from words.
template<class Code>
[[loom::inline, loom::fastmath]] static float backbone_channel(unsigned token, Code code, unsigned c,
    const std::bfloat16_t* words, const _Float16* acoustic) {
  float word = float(words[token * hidden + c]);
  if (token - speech_start < vocab) {
    word = (word + float(acoustic[code(1) * hidden + c])) * 0.7071067811865475f;
  }
  return word;
}

template<class Code>
[[loom::inline, loom::fastmath]] static float side_channel(unsigned token, Code code, unsigned c, const _Float16* acoustic) {
  float sum = 0.0f;
  if (token - speech_start < vocab) {
    [[loom::unroll]] for (unsigned book = 2; book < books; ++book) {
      sum += float(acoustic[((book - 1) * vocab + code(book)) * hidden + c]);
    }
  }
  return sum;
}

template<class Code>
[[loom::inline, loom::fastmath]] static void embed_frame(unsigned token, Code code, const std::bfloat16_t* words,
    const _Float16* acoustic, float* backbone, float* side) {
  unsigned row = k::workgroup::id.y;
  for (unsigned c = channel(); c < hidden; c += k::workgroup::count.x * threads) {
    backbone[row * hidden + c] = backbone_channel(token, code, c, words, acoustic);
    side[row * hidden + c] = side_channel(token, code, c, acoustic);
  }
}

// These two grids consume different parts of the same sampled frame. The
// backbone input is ready eight codebook draws before the acoustic side input.
FISH_KERNEL(row_panels) void fish_frame_backbone_input(const unsigned* frames, const std::bfloat16_t* words,
    const _Float16* acoustic, float* backbone) {
  unsigned row = k::workgroup::id.y;
  const unsigned* frame = frames + row * (books + 1);
  for (unsigned c = channel(); c < hidden; c += k::workgroup::count.x * threads) {
    backbone[row * hidden + c] = backbone_channel(frame[0], [=](unsigned book) { return frame[book + 1]; }, c, words, acoustic);
  }
}

FISH_KERNEL(row_panels) void fish_frame_side_input(const unsigned* frames, const _Float16* acoustic, float* side) {
  unsigned row = k::workgroup::id.y;
  const unsigned* frame = frames + row * (books + 1);
  for (unsigned c = channel(); c < hidden; c += k::workgroup::count.x * threads) {
    side[row * hidden + c] = side_channel(frame[0], [=](unsigned book) { return frame[book + 1]; }, c, acoustic);
  }
}

FISH_KERNEL(row_panels) void fish_frame_input(const unsigned* frames, const std::bfloat16_t* words,
    const _Float16* acoustic, float* backbone, float* side) {
  const unsigned* frame = frames + k::workgroup::id.y * (books + 1);
  embed_frame(frame[0], [=](unsigned book) { return frame[book + 1]; }, words, acoustic, backbone, side);
}

FISH_KERNEL(row_panels) void fish_prediction_input(const unsigned* work, const unsigned short* stream,
    unsigned origin, unsigned stride, const std::bfloat16_t* words, const _Float16* acoustic, float* backbone, float* side) {
  unsigned row = k::workgroup::id.y;
  unsigned slot = work[batch::members_at() / 4 + row];
  unsigned frame = work[batch::seeds_at() / 4 + slot * 4 + 2];
  if (frame) {
    const unsigned short* codes = stream + origin + batch::code_index(slot, frame - 1, stride);
    embed_frame(speech_start + codes[0], [=](unsigned book) { return unsigned(codes[book]); }, words, acoustic, backbone, side);
  } else {
    const unsigned* prompt = work + batch::current_at(batch::batch_rows()) / 4 + row * (books + 1);
    embed_frame(prompt[0], [=](unsigned book) { return prompt[book + 1]; }, words, acoustic, backbone, side);
  }
}

// Each row feeds the following projection as [normalized embedding, normalized
// hidden state]. The two workgroups own disjoint halves of that same row.
static inline fish::Configuration tower_input_grid(unsigned rows) {
  return {{2, rows, 1}, {threads, 1, 1}};
}

extern "C" [[loom::kernel(tower_input_grid), loom::fastmath]]
void fish_tower_input_norm(const int* labels, const _Float16* embedding,
    const float* side, const float* hidden_state, [[loom::noalias]] const std::bfloat16_t* embedding_scale,
    [[loom::noalias]] const std::bfloat16_t* hidden_scale, [[loom::noalias]] float* output, unsigned book, unsigned first) {
  unsigned row = k::workgroup::id.y;
  float* destination = output + row * (2 * hidden);
  if (k::workgroup::id.x == 1) {
    normalize_row(hidden_scale, destination + hidden, [=](unsigned d) { return hidden_state[row * hidden + d]; });
    return;
  }
  const int* frame = labels + row * (books + 1);
  bool speech = unsigned(frame[0]) - speech_start < vocab;
  if (speech) {
    unsigned code = unsigned(frame[1 + book]);
    const _Float16* word = embedding + code * hidden;
    if (first) {
      normalize_row(embedding_scale, destination, [=](unsigned d) { return float(word[d]) + side[row * hidden + d]; });
    } else {
      normalize_row(embedding_scale, destination, [=](unsigned d) { return float(word[d]); });
    }
  } else if (first) {
    normalize_row(embedding_scale, destination, [=](unsigned d) { return side[row * hidden + d]; });
  } else {
    normalize_row(embedding_scale, destination, [](unsigned) { return 0.0f; });
  }
}

static inline fish::Configuration rms_grid(unsigned rows, unsigned columns, unsigned work_per_row) {
  return {{columns, rows * work_per_row, 1}, {rms_threads, 1, 1}};
}

// The first 64 lanes accumulate the same 32 squares in the same order as
// the embedding row. All lanes then read packed gains and write four
// consecutive channels. The activation row fits in 8 KiB across both passes.
extern "C" [[loom::kernel(rms_grid), loom::fastmath]] void fish_rms(const float* input, [[loom::noalias]] const std::bfloat16_t* scale, [[loom::noalias]] float* output,
    unsigned stride, unsigned offset) {
  constexpr unsigned channels = 4;
  using Values = float __attribute__((ext_vector_type(channels)));
  using Gains = std::bfloat16_t __attribute__((ext_vector_type(channels)));
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  const float* row_input = input + row * hidden;
  float square = 0.0f;
  if (lane < threads) {
    [[loom::unroll]] for (unsigned i = 0; i < hidden / threads; ++i) {
      float value = row_input[lane + i * threads];
      square += value * value;
    }
  }
  float inverse = inverse_rms(square);
  auto values = loom::buffer::view<hidden>(row_input, {});
  auto gains = loom::buffer::view<hidden>(scale, {});
  auto result = loom::buffer::view<hidden>(output + row * stride + offset, {});
  [[loom::unroll]] for (unsigned i = 0; i < hidden / (rms_threads * channels); ++i) {
    unsigned first = channels * (lane + i * rms_threads);
    Values weight = loom::convert<Values>(loom::vector::load<Gains>(gains, {first}));
    Values value = loom::vector::load<Values>(values, {first});
    loom::vector::store((value * inverse) * (weight + 1.0f), result, {first});
  }
}

FISH_KERNEL(row_panels) void fish_add(const float* x, const float* delta, float* y, unsigned width) {
  unsigned base = k::workgroup::id.y * width;
  for (unsigned c = channel(); c < width; c += k::workgroup::count.x * threads) {
    unsigned i = base + c;
    y[i] = x[i] + delta[i];
  }
}

FISH_KERNEL(row_panels) void fish_swiglu(const float* gate, const float* up, float* product, unsigned width) {
  unsigned base = k::workgroup::id.y * width;
  for (unsigned c = channel(); c < width; c += k::workgroup::count.x * threads) {
    unsigned i = base + c;
    product[i] = m::approximate::siluf(gate[i]) * up[i];
  }
}
#undef FISH_KERNEL
