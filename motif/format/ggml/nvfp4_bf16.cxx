// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/vector.h>
#include <stdfloat>

using Bytes8 = unsigned char __attribute__((ext_vector_type(8)));
using Bytes16 = unsigned char __attribute__((ext_vector_type(16)));
using Bytes32 = unsigned char __attribute__((ext_vector_type(32)));
using Codebook = loom::type::buffer<const unsigned char>;
using Weights = std::bfloat16_t __attribute__((ext_vector_type(16)));

Bytes16 ggml_nvfp4_unpack_indices(Bytes8 packed);

namespace {
struct ScaleTable {
  // Each row holds the low bytes of eight positive BF16 weights, then their high bytes.
  Bytes16 rows[128];
};

constexpr ScaleTable make_scale_table() {
  ScaleTable table{};
  constexpr float magnitudes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (unsigned row = 0; row < 128; ++row) {
    unsigned exponent = row >> 3;
    unsigned fraction = row & 7;
    float scale = exponent ? __builtin_bit_cast(float, ((120u + exponent) << 23) | (fraction << 20)) : float(fraction) / 512.0f;
    for (unsigned i = 0; i < 8; ++i) {
      // The three UE4M3 fraction bits and E2M1 product fit exactly in BF16.
      unsigned bits = __builtin_bit_cast(unsigned, scale * magnitudes[i]);
      table.rows[row][i] = static_cast<unsigned char>(bits >> 16);
      table.rows[row][8 + i] = static_cast<unsigned char>(bits >> 24);
    }
  }
  return table;
}

alignas(64) constexpr ScaleTable scale_table = make_scale_table();

[[loom::op("vector.table.lookup")]] Bytes16 lookup(Bytes8 values, Bytes16 indices);
}  // namespace

[[loom::inline]] Codebook ggml_nvfp4_bf16_codebook() {
  return loom::buffer::root(reinterpret_cast<const unsigned char*>(&scale_table));
}

[[loom::inline]] Weights ggml_nvfp4_scaled_bf16(Codebook codebook, unsigned char scale, Bytes8 packed) {
  // GGML reserves raw 0x7f for zero. Raw 0xff selects the largest magnitude.
  auto rows = loom::buffer::view<128, 16>(codebook, {});
  Bytes16 row = loom::vector::load<Bytes16>(rows, {scale == 127 ? 0u : scale & 127u, 0u});
  Bytes16 codes = ggml_nvfp4_unpack_indices(packed);
  Bytes16 magnitude = codes & 7;
  Bytes16 low = lookup(loom::vector::slice<Bytes8>(row, 0u), magnitude);
  Bytes16 high = lookup(loom::vector::slice<Bytes8>(row, 8u), magnitude);
  Bytes16 sign = (codes & 8) << 4;
  return loom::vector::bitcast<Weights>(loom::vector::interleave<0, Bytes32>(low, high | sign));
}
