// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include "cohort.h"
#include <stdfloat>
#include <loomcxx/scalar.h>

namespace batch = fish::batch;
namespace k = loom::kernel;
namespace m = loom::scalar;

namespace {
constexpr unsigned hidden = 2048;
constexpr unsigned books = 10;
constexpr unsigned vocab = 4096;
constexpr unsigned speech_start = 248099;
constexpr unsigned threads = 64;

[[loom::inline]] unsigned channel() {
  return k::workgroup::id.x * threads + k::workitem::id.x;
}

// The checkpoint stores gamma minus one. Each workgroup owns a row or half-row.
// Lanes read neighboring channels and retain their values across the reduction.
// The learned scale and writable activation have distinct bindings, so gain
// loads can overlap the reduction and output stores.
template<class Read>
[[loom::inline, loom::fastmath]] void normalize_row(const float* scale, float* output, Read read) {
  constexpr unsigned channels_per_lane = hidden / threads;
  unsigned lane = k::workitem::id.x;
  float values[channels_per_lane];
  float square = 0.0f;
  [[loom::unroll]] for (unsigned i = 0; i < channels_per_lane; ++i) {
    float x = read(lane + i * threads);
    values[i] = x;
    square += x * x;
  }
  float inverse = m::approximate::rsqrtf(k::workgroup::reduce::addf(square) / float(hidden) + 1.0e-6f);
  [[loom::unroll]] for (unsigned i = 0; i < channels_per_lane; ++i) {
    unsigned d = lane + i * threads;
    output[d] = values[i] * inverse * (1.0f + scale[d]);
  }
}
}
#define FISH_KERNEL(grid) extern "C" [[loom::kernel(fish::grid), loom::fastmath]]

// Prompt rows contain the tokenizer ID and all ten acoustic labels. The
// backbone hears book one immediately. The acoustic tower receives books two
// through nine as a side input only on its first shared layer.
template<class Code>
[[loom::inline, loom::fastmath]] static void embed_frame(unsigned token, Code code, const std::bfloat16_t* words,
    const _Float16* acoustic, float* backbone, float* side) {
  unsigned row = k::workgroup::id.y;
  for (unsigned c = channel(); c < hidden; c += k::workgroup::count.x * threads) {
    float word = float(words[token * hidden + c]);
    float extra = 0.0f;
    if (token - speech_start < vocab) {
      unsigned first = code(1);
      word = (word + float(acoustic[(vocab + first) * hidden + c])) * 0.7071067811865475f;
      [[loom::unroll]] for (unsigned book = 2; book < books; ++book) {
        unsigned id = code(book);
        extra += float(acoustic[(book * vocab + id) * hidden + c]);
      }
    }
    backbone[row * hidden + c] = word;
    side[row * hidden + c] = extra;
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
  unsigned slot = work[batch::members_at / 4 + row];
  unsigned frame = work[batch::seeds_at / 4 + slot * 4 + 2];
  if (frame) {
    const unsigned short* codes = stream + origin + batch::code_index(slot, frame - 1, stride);
    embed_frame(speech_start + codes[0], [=](unsigned book) { return unsigned(codes[book]); }, words, acoustic, backbone, side);
  } else {
    const unsigned* prompt = work + batch::current_at(batch::slots) / 4 + row * (books + 1);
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
    const float* side, const float* hidden_state, [[loom::noalias]] const float* embedding_scale,
    [[loom::noalias]] const float* hidden_scale, [[loom::noalias]] float* output, unsigned book, unsigned first) {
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

FISH_KERNEL(rows_xy) void fish_rms(const float* input, [[loom::noalias]] const float* scale, [[loom::noalias]] float* output,
    unsigned stride, unsigned offset) {
  unsigned row = k::workgroup::id.y;
  normalize_row(scale, output + row * stride + offset,
                [=](unsigned d) { return input[row * hidden + d]; });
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
