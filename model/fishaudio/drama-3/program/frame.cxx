// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <stdfloat>
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace m = loom::scalar;

namespace {
constexpr unsigned hidden = 2048;
constexpr unsigned books = 10;
constexpr unsigned vocab = 4096;
constexpr unsigned speech_start = 248099;
constexpr unsigned threads = 64;

k::configuration launch(unsigned x, unsigned rows, unsigned z) {
  return {{x, rows, z}, {threads, 1, 1}};
}
[[loom::inline]] unsigned channel() {
  return k::workgroup::id.x * threads + k::workitem::id.x;
}
}
#define FISH_KERNEL extern "C" [[loom::kernel(launch), loom::fastmath]]

// Prompt rows contain the tokenizer ID and all ten acoustic labels. The
// backbone hears book one immediately. The acoustic tower receives books two
// through nine as a side input only on its first shared layer.
FISH_KERNEL void fish_frame_input(const int* frames, const std::bfloat16_t* words,
    const _Float16* acoustic, float* backbone, float* side) {
  unsigned c = channel();
  unsigned row = k::workgroup::id.y;
  const int* frame = frames + row * (books + 1);
  unsigned token = unsigned(frame[0]);
  float word = float(words[token * hidden + c]);
  float extra = 0.0f;
  if (token - speech_start < vocab) {
    unsigned code = unsigned(frame[2]);
    word = (word + float(acoustic[(vocab + code) * hidden + c])) * 0.7071067811865475f;
    [[loom::unroll]] for (unsigned book = 2; book < books; ++book) {
      unsigned id = unsigned(frame[book + 1]);
      extra += float(acoustic[(book * vocab + id) * hidden + c]);
    }
  }
  backbone[row * hidden + c] = word;
  side[row * hidden + c] = extra;
}

// With a teacher-supplied successor use its code at this depth. At generation
// the same record holds the sampled semantic label and earlier residuals.
FISH_KERNEL void fish_tower_input(const int* labels, const _Float16* embedding,
    const float* side, float* output, unsigned book, unsigned first) {
  unsigned c = channel();
  unsigned row = k::workgroup::id.y;
  unsigned token = unsigned(labels[row * 11]);
  float x = 0.0f;
  if (token - speech_start < vocab) {
    unsigned code = unsigned(labels[row * 11 + 1 + book]);
    x = float(embedding[code * hidden + c]);
  }
  output[row * hidden + c] = first ? x + side[row * hidden + c] : x;
}

// A row may be written into either half of the tower's [embedding,hidden]
// projection input. The language and acoustic checkpoint norms store gamma-1.
FISH_KERNEL void fish_rms(const float* input, const float* scale, float* output,
    unsigned width, unsigned stride, unsigned offset) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  float sq = 0.0f;
  for (unsigned d = lane; d < width; d += threads) {
    float x = input[row * width + d];
    sq += x * x;
  }
  float inverse = m::approximate::rsqrtf(k::workgroup::reduce::addf(sq) / float(width) + 1.0e-6f);
  for (unsigned d = lane; d < width; d += threads)
    output[row * stride + offset + d] = input[row * width + d] * inverse * (1.0f + scale[d]);
}

FISH_KERNEL void fish_add(const float* x, const float* delta, float* y, unsigned width) {
  unsigned i = k::workgroup::id.y * width + channel();
  y[i] = x[i] + delta[i];
}

FISH_KERNEL void fish_swiglu(const float* gate, const float* up, float* product, unsigned width) {
  unsigned i = k::workgroup::id.y * width + channel();
  product[i] = m::approximate::siluf(gate[i]) * up[i];
}
#undef FISH_KERNEL
