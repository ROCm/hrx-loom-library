// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "expert_sparse.h"
#include "motif/format/ggml/q8_0.h"

#include <loomcxx/numeric.h>

namespace sparse = inkling::expert::sparse;
using sparse::BFloat;
using sparse::Index;
using sparse::Values;
using sparse::Words;
using Offset = loom::type::offset;
using Weights = loom::type::buffer<const unsigned char>;
using Floats = float __attribute__((ext_vector_type(16)));
using SignedCodes = signed char __attribute__((ext_vector_type(16)));

struct Codes {
  // Signed NVFP4 magnitudes for the sixteen weights.
  SignedCodes coefficients;
  // FP32 multiplier for this group of codes.
  float scale;
};

Codes ggml_nvfp4_load_codes16(Weights weights, Offset row_origin, Index packet);

namespace {
template <bool Nvfp4>
struct Ggml {
  using Input = sparse::BFloatRows;
  static constexpr unsigned columns = Nvfp4 ? 2 : 1;
  static constexpr bool interleaved = false;

  static constexpr unsigned row_bytes(unsigned width) { return Nvfp4 ? (width / 64) * 36 : (width / 32) * 34; }

  LOOM_INLINE static auto codes(Weights weights, unsigned origin, unsigned packet) {
    if constexpr (Nvfp4) return ggml_nvfp4_load_codes16(weights, Offset{origin}, Index{packet});
    else return ggml_q8_0_load_row_chunk16(weights, Offset{origin}, Index{packet});
  }

  LOOM_INLINE static sparse::Weight weight(Weights weights, auto, unsigned origin, unsigned packet) {
    auto w = codes(weights, origin, packet);
    return {loom::convert<Values>(loom::convert<Floats>(w.coefficients)), w.scale};
  }

  LOOM_INLINE static float expert_scale(const float* scales, unsigned expert) { return scales[expert]; }
  LOOM_INLINE static float expert_scale(float scale, unsigned) { return scale; }
  LOOM_INLINE static BFloat gate(BFloat g, BFloat up, const float*, unsigned) { return BFloat(inkling::expert::clipped_swiglu(float(g), float(up))); }
};
}  // namespace

[[loom::kernel(sparse::grid)]] void inkling_routed_gate_global_nvfp4(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, const float* scales, BFloat* result) {
  sparse::project<true, Ggml<true>>(epoch, routes, plan, activations, weights, scales, nullptr, result);
}

[[loom::kernel(sparse::grid)]] void inkling_routed_down_global_nvfp4(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, const float* scales, BFloat* result) {
  sparse::project<false, Ggml<true>>(epoch, routes, plan, activations, weights, scales, nullptr, result);
}

[[loom::kernel(sparse::grid)]] void inkling_routed_gate_global_q8(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, BFloat* result) {
  sparse::project<true, Ggml<false>>(epoch, routes, plan, activations, weights, 1.f, nullptr, result);
}

[[loom::kernel(sparse::grid)]] void inkling_routed_down_global_q8(const unsigned* epoch, Words routes, Words plan, const BFloat* activations, Weights weights, BFloat* result) {
  sparse::project<false, Ggml<false>>(epoch, routes, plan, activations, weights, 1.f, nullptr, result);
}
