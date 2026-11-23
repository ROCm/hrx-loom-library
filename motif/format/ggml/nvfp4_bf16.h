// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>
#include <stdfloat>

namespace ggml::nvfp4 {
using Buffer = loom::type::buffer<const unsigned char>;
using Bytes8 = unsigned char __attribute__((ext_vector_type(8)));
using Values = std::bfloat16_t __attribute__((ext_vector_type(16)));

struct Packet {
  // UE4M3 scale shared by the sixteen weights.
  unsigned char scale;
  // Eight bytes holding two E2M1 codes each. The low nibbles come first.
  Bytes8 codes;
};
}  // namespace ggml::nvfp4

// Packet ordinals address sixteen weights within a row of 36-byte GGML blocks.
ggml::nvfp4::Packet ggml_nvfp4_load_chunk16(ggml::nvfp4::Buffer weights, loom::type::offset row, loom::type::index packet);

ggml::nvfp4::Buffer ggml_nvfp4_bf16_codebook();
ggml::nvfp4::Values ggml_nvfp4_scaled_bf16(ggml::nvfp4::Buffer codebook, unsigned char scale, ggml::nvfp4::Bytes8 packed);
