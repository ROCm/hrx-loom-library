// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <stdfloat>

namespace inkling::depth {

constexpr unsigned channels = 2304;
constexpr unsigned slots = 8;
// The decoder keeps saved block and recurrent endpoints in the other slots.
constexpr unsigned current_slot = slots - 1;
// The controller reads the inverse RMS at channel 2304. The trailer keeps
// the next row aligned for four-wide weight and activation loads.
constexpr unsigned mixture_stride = channels + 4;

// A learned depth query reads the selected bank slots in chronological order.
struct Sources {
  // Three bits per slot, oldest first.
  unsigned order;
  // Number of contributing slots, including the current row.
  unsigned count;
};

struct Visit {
  // Slot for the incoming normalized row at a six-layer boundary.
  unsigned snapshot;
  // Saved boundaries followed by the incoming row.
  Sources attention;
  // Includes this visit's boundary, followed by the post-attention row.
  Sources experts;
  // Preceding pass midpoint and endpoint, packed oldest first.
  unsigned previous;
};

constexpr unsigned threads = 128;
constexpr unsigned columns_per_thread = channels / threads;

template <unsigned GroupsPerUnit>
static loom::kernel::configuration row_grid(unsigned rows, unsigned compute_units) {
  unsigned budget = GroupsPerUnit * compute_units;
  return {{rows < budget ? rows : budget, 1, 1}, {threads, 1, 1}};
}

// Embeddings scale by a rounded FP32 reciprocal. The recurrent controller
// divides the accumulated sum; the two round differently at BF16 ties.
enum class Mean { quotient, reciprocal_product };

template <Mean Method = Mean::quotient>
LOOM_INLINE static float inverse_rms(float lane_squares) {
  float squares = loom::kernel::workgroup::reduce::addf(lane_squares);
  float mean = Method == Mean::reciprocal_product ? squares * (1.f / float(channels)) : squares / float(channels);
  return loom::scalar::approximate::rsqrtf(mean + 1.e-6f);
}

// The trained gains are BF16 in the publisher checkpoint and F32 in GGUF.
// Widen the stored coefficient before multiplying the normalized channel.
[[loom::config("inkling.weights.publisher")]] extern const bool publisher_weights;

LOOM_INLINE static float channel_gain(const void* weights, unsigned channel) {
  if (publisher_weights) return float(static_cast<const std::bfloat16_t*>(weights)[channel]);
  return static_cast<const float*>(weights)[channel];
}

// Each lane retains its columns across the reduction. Embedding and
// controller rows both round once, after applying the learned channel weight.
template <Mean Method, typename Input>
LOOM_INLINE static void normalize_weighted(const unsigned* epoch, const Input* input, const void* weight, std::bfloat16_t* output) {
  unsigned lane = loom::kernel::workitem::id.x;
  for (unsigned row = loom::kernel::workgroup::id.x; row < epoch[0]; row += unsigned(loom::kernel::workgroup::count.x)) {
    float values[columns_per_thread];
    float squares = 0.f;
    [[loom::unroll]] for (unsigned k = 0; k < columns_per_thread; ++k) {
      float value = float(input[row * channels + lane + k * threads]);
      values[k] = value;
      squares += value * value;
    }
    float inverse = inverse_rms<Method>(squares);
    [[loom::unroll]] for (unsigned k = 0; k < columns_per_thread; ++k) {
      unsigned column = k * threads + lane;
      output[row * channels + column] = std::bfloat16_t(values[k] * inverse * channel_gain(weight, column));
    }
  }
}

}  // namespace inkling::depth

// The command specializes the visit plan before recording any dispatches.
inkling::depth::Visit inkling_visit_depth(unsigned visit, unsigned layer);
