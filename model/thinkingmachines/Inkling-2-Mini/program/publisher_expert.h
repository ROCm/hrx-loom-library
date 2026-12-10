// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "expert.h"
#include "motif/format/block_scaled/packet.h"
#include <loomcxx/math.h>

namespace inkling::expert::publisher {
using Operand = block_scaled::BFloat16x16;
using block_scaled::E4M3x16;
using block_scaled::Nibbles16;

// Each NVFP4 activation row keeps its FP32 peak followed by two payload
// words and one scale word per sixteen channels. MXFP8 activations arrive
// rounded to the checkpoint grid and stored as contiguous BF16.
template <unsigned Width>
LOOM_INLINE static Operand input_packet(const unsigned* input, unsigned row, unsigned packet) {
  unsigned at = row * packed_row_words(Width) + 1 + 3 * packet;
  return block_scaled::decode(Nibbles16{input[at], input[at + 1]}, input[at + 2]);
}

template <unsigned Width>
LOOM_INLINE static Operand input_packet(const Operand* input, unsigned row, unsigned packet) {
  return input[row * (Width / 16) + packet];
}

template <unsigned Width>
LOOM_INLINE static float input_scale(const unsigned* input, unsigned row) {
  float peak = __builtin_bit_cast(float, input[row * packed_row_words(Width)]);
  return peak * (1.0f / activation_range);
}

template <unsigned Width>
LOOM_INLINE static float input_scale(const Operand*, unsigned) { return 1.0f; }

LOOM_INLINE static Operand weight_packet(const Nibbles16* weights, const unsigned char* scales, unsigned packet) {
  return block_scaled::decode(weights[packet], scales[packet]);
}

LOOM_INLINE static Operand weight_packet(const E4M3x16* weights, const unsigned char* scales, unsigned packet) {
  return block_scaled::decode(weights[packet], scales[packet / 2]);
}

// expm1 preserves the small magnitudes at which a gate may round into a
// different activation code. Its argument stays nonpositive at either cap.
LOOM_INLINE static float tanh_bounded(float value) {
  float q = -loom::scalar::approximate::expm1f(-2.0f * loom::scalar::absf(value));
  return loom::scalar::copysignf(q / (2.0f - q), value);
}

// The routed gain acts before BF16 rounding and the next activation quantization.
LOOM_INLINE static std::bfloat16_t activated(std::bfloat16_t primary, std::bfloat16_t secondary, float gain) {
  float gate = float(primary);
  float sigmoid = 1.0f / (1.0f + loom::scalar::approximate::expf(-gate));
  float clipped_gate = 4.0f * tanh_bounded(gate * 0.25f);
  float clipped_up = 25.0f * tanh_bounded(float(secondary) * 0.04f);
  return std::bfloat16_t(((clipped_gate * sigmoid) * clipped_up) * gain);
}
}  // namespace inkling::expert::publisher
