// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>

namespace ggml::q8_0 {
using Buffer = loom::type::buffer<const unsigned char>;
using Codes = signed char __attribute__((ext_vector_type(16)));

struct Packet {
  // Exact signed codes in the stored order.
  Codes coefficients;
  // Shared FP16 block scale expanded to FP32.
  float scale;
};
}  // namespace ggml::q8_0

// Packet ordinals count groups of sixteen codes from the start of a GGUF row.
ggml::q8_0::Packet ggml_q8_0_load_row_chunk16(ggml::q8_0::Buffer weights, loom::type::offset row, loom::type::index packet);
