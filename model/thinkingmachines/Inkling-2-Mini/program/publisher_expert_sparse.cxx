// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert_sparse.h"
#include "publisher_expert.h"

namespace sparse = inkling::expert::sparse;
namespace publisher = inkling::expert::publisher;
using block_scaled::E4M3x16;
using block_scaled::Nibbles16;
using sparse::BFloat;
using sparse::Index;
using sparse::Words;

namespace {
struct PackedRows {
  template <unsigned Width>
  LOOM_INLINE static const unsigned* bind(const unsigned* input, Index) { return input; }
  template <unsigned Width>
  LOOM_INLINE static sparse::Values packet(const unsigned* input, unsigned row, unsigned packet) {
    return publisher::input_packet<Width>(input, row, packet);
  }
  template <unsigned Width>
  LOOM_INLINE static float scale(float outer, const unsigned* input, unsigned row) {
    return outer * publisher::input_scale<Width>(input, row);
  }
};

struct NvScales {
  // One E4M3 scale for sixteen E2M1 weights.
  const unsigned char* blocks;
  // FP32 peak for each expert.
  const float* peaks;
  // FP32 normalization shared by every expert in the tensor.
  const float* denominator;
};

// Both layouts interleave gate and up rows in the payload byte stream.
// NVFP4 incorporates the packet scale before the dot. MXFP8 keeps the
// scale in FP32 until after all sixteen products have been accumulated.
template <class Rows, class Payload>
struct Publisher {
  using Input = Rows;
  static constexpr unsigned columns = 1;
  static constexpr bool interleaved = true;
  static constexpr unsigned packet_bytes = sizeof(Payload);
  static constexpr unsigned row_bytes(unsigned width) { return (width / 16) * packet_bytes; }

  LOOM_INLINE static sparse::Weight weight(const Nibbles16* weights, NvScales scales, unsigned origin, unsigned packet) {
    return {publisher::weight_packet(weights, scales.blocks, origin / packet_bytes + packet), 1.f};
  }
  LOOM_INLINE static sparse::Weight weight(const E4M3x16* weights, const unsigned char* scales, unsigned origin, unsigned packet) {
    using Float32x16 = float __attribute__((ext_vector_type(16)));
    // Each row starts on a complete 32-element scale group. Its uniform
    // scale origin is independent of each lane's sixteen-element packet.
    float scale = block_scaled::e8m0_scale(scales[origin / 32 + packet / 2]);
    auto coefficients = loom::convert<sparse::Values>(loom::convert<Float32x16>(weights[origin / packet_bytes + packet]));
    return {coefficients, scale};
  }
  LOOM_INLINE static float expert_scale(NvScales scales, unsigned expert) { return scales.peaks[expert] / scales.denominator[0]; }
  LOOM_INLINE static float expert_scale(const unsigned char*, unsigned) { return 1.0f; }
  LOOM_INLINE static BFloat gate(BFloat g, BFloat up, const float* gains, unsigned slot) { return publisher::activated(g, up, gains[slot]); }
};
using Nvfp4 = Publisher<PackedRows, Nibbles16>;
using Mxfp8 = Publisher<sparse::BFloatRows, E4M3x16>;
}  // namespace

[[loom::kernel(sparse::grid)]] void inkling_publisher_nvfp4_gate_sparse(const unsigned* epoch, Words routes, Words plan, const unsigned* input, const Nibbles16* weights, const unsigned char* scales, const float* peaks, const float* denominator, const float* gains, BFloat* output) {
  sparse::project<true, Nvfp4>(epoch, routes, plan, input, weights, NvScales{scales, peaks, denominator}, gains, output);
}

[[loom::kernel(sparse::grid)]] void inkling_publisher_nvfp4_down_sparse(const unsigned* epoch, Words routes, Words plan, const unsigned* input, const Nibbles16* weights, const unsigned char* scales, const float* peaks, const float* denominator, BFloat* output) {
  sparse::project<false, Nvfp4>(epoch, routes, plan, input, weights, NvScales{scales, peaks, denominator}, nullptr, output);
}

[[loom::kernel(sparse::grid)]] void inkling_publisher_mxfp8_gate_sparse(const unsigned* epoch, Words routes, Words plan, const BFloat* input, const E4M3x16* weights, const unsigned char* scales, const float* gains, BFloat* output) {
  sparse::project<true, Mxfp8>(epoch, routes, plan, input, weights, scales, gains, output);
}

[[loom::kernel(sparse::grid)]] void inkling_publisher_mxfp8_down_sparse(const unsigned* epoch, Words routes, Words plan, const BFloat* input, const E4M3x16* weights, const unsigned char* scales, BFloat* output) {
  sparse::project<false, Mxfp8>(epoch, routes, plan, input, weights, scales, nullptr, output);
}
