// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/tensor/matrix_wmma.h"
#include "motif/tensor/matrix_panel.h"
#include "vision_geometry.h"
#include <loomcxx/math.h>
#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
namespace matrix = tensor::matrix::wave32;
namespace vision = inkling::vision;
using vision::element_grid;
using Half = std::float16_t;
using Float2 = float __attribute__((ext_vector_type(2)));
using Half2 = Half __attribute__((ext_vector_type(2)));
using Half8 = Half __attribute__((ext_vector_type(8)));
using Half16 = Half __attribute__((ext_vector_type(16)));
using tensor::matrix::Accumulator;
using tensor::matrix::HalfBits;

// One wave owns sixteen queries in one head. Four waves share a workgroup,
// and the physical grid is bounded across all sixteen heads.
static kernel::configuration attention_grid(unsigned rows, unsigned units) {
  unsigned groups = (rows + 63) / 64, limit = (4 * units + 15) / 16;
  return {{groups < limit ? groups : limit, 16, 1}, {128, 1, 1}};
}

[[loom::inline]] static Float2 rotate(Float2 pair, float cosine, float sine) {
  return {pair[0] * cosine - pair[1] * sine, pair[0] * sine + pair[1] * cosine};
}

// Each Q/K tile holds sixteen 64-channel rows. V is transposed within
// the same tile at publication. All three planes reuse the FFN workspace.
[[loom::kernel(element_grid)]] void inkling_vision_pack(const unsigned* merged_rows, const vision::Byte* batch, const Float2* query, const Float2* key, const Float2* value, Half* packed) {
  unsigned rows = vision::encoder_rows(merged_rows), tiles = (rows + 15) / 16;
  unsigned plane_elements = 16 * tiles * 1024, columns = vision::patch_axis(vision::image_plane(batch).width);
  for (unsigned i = vision::first_element(); i < 16 * tiles * 512; i += vision::element_stride()) {
    unsigned row = i / 512, head = (i / 32) % 16, pair = i % 32;
    unsigned tile = (head * tiles + row / 16) * 1024;
    Float2 q{}, k{}, v{};
    if (row < rows) {
      unsigned coordinate = row ? 1 + (pair < 16 ? (row - 1) % columns : (row - 1) / columns) : 0;
      float angle = float(coordinate) * approximate::exp2f(-float(pair % 16) * 0.8304820237218406f);
      float cosine = approximate::cosf(angle), sine = approximate::sinf(angle);
      q = rotate(query[i], cosine, sine);
      k = rotate(key[i], cosine, sine);
      v = value[i];
    }
    unsigned element = tile + (row % 16) * 64 + 2 * pair;
    *reinterpret_cast<Half2*>(packed + element) = loom::convert<Half2>(q);
    *reinterpret_cast<Half2*>(packed + plane_elements + element) = loom::convert<Half2>(k);
    unsigned transposed = 2 * plane_elements + tile + 32 * pair + row % 16;
    packed[transposed] = Half(v[0]);
    packed[transposed + 16] = Half(v[1]);
  }
}

[[loom::inline]] static Half16 load(const Half16* row) { return matrix::load_operand<Half16, Half8>(row); }

[[loom::inline]] static Accumulator product(Half16 left, Half16 right, Accumulator prior) {
  return tensor::matrix::panel_product(matrix::layout().operand_elements, false, __builtin_bit_cast(HalfBits, left), __builtin_bit_cast(HalfBits, right), prior);
}

[[loom::inline]] static Accumulator add_values(const Half16* input, Half16 weights, Half16 remainder, Accumulator prior) {
  Half16 value = load(input);
  return product(remainder, value, product(weights, value, prior));
}

// Online softmax keeps the running maximum, unrounded mass, and four
// output fragments in FP32. No query-by-key score matrix is materialized.
[[loom::kernel(attention_grid)]] void inkling_vision_matrix_attention(const unsigned* merged_rows, const Half* packed, float* output) {
  unsigned rows = vision::encoder_rows(merged_rows), tiles = (rows + 15) / 16;
  unsigned plane_elements = 16 * tiles * 1024, head = kernel::workgroup::id.y;
  unsigned lane = kernel::subgroup::lane_id(), column = lane % 16;
  unsigned first = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = 4 * unsigned(kernel::workgroup::count.x);
  const Half* input = packed + head * tiles * 1024;
  for (unsigned tile = first; tile < tiles; tile += stride) {
    const auto* query = reinterpret_cast<const Half16*>(input + tile * 1024 + column * 64);
    Half16 q0 = load(query), q1 = load(query + 1), q2 = load(query + 2), q3 = load(query + 3);
    Accumulator peak{}, mass{}, sum0{}, sum1{}, sum2{}, sum3{};
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) peak[i] = -1.e30f;
    for (unsigned page = 0; page < tiles; ++page) {
      const auto* keys = reinterpret_cast<const Half16*>(input + plane_elements + page * 1024 + column * 64);
      Accumulator scores = product(q0, load(keys), {});
      scores = product(q1, load(keys + 1), scores);
      scores = product(q2, load(keys + 2), scores);
      scores = product(q3, load(keys + 3), scores);
      bool live = page * 16 + column < rows;
      [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) scores[i] = live ? scores[i] * 0.125f : -1.e30f;
      Accumulator next = loom::vector::maxnumf(peak, scores);
      [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) next = loom::vector::maxnumf(next, kernel::subgroup::shuffle_xor(next, 1u << i, 16).value);
      Accumulator scale{}, probability{};
      [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
        scale[i] = approximate::expf(peak[i] - next[i]);
        probability[i] = live ? approximate::expf(scores[i] - next[i]) : 0.0f;
      }
      peak = next;
      mass = mass * scale + probability;
      // The native result-to-left-operand transfer rounds to BF16. Carry
      // its rounding remainder through a second FP16 value contraction.
      auto rounded = loom::convert<matrix::BFloat16x8>(probability);
      Half16 weights = loom::convert<Half16>(matrix::repack_lhs(probability));
      Half16 remainder = loom::convert<Half16>(matrix::repack_lhs(probability - loom::convert<Accumulator>(rounded)));
      const auto* values = reinterpret_cast<const Half16*>(input + 2 * plane_elements + page * 1024) + column;
      sum0 = add_values(values, weights, remainder, sum0 * scale);
      sum1 = add_values(values + 16, weights, remainder, sum1 * scale);
      sum2 = add_values(values + 32, weights, remainder, sum2 * scale);
      sum3 = add_values(values + 48, weights, remainder, sum3 * scale);
    }
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) mass += kernel::subgroup::shuffle_xor(mass, 1u << i, 16).value;
    [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) {
      unsigned row = matrix::row(tile * 16, lane / 16, i);
      if (row < rows) {
        float* channels = output + row * 1024 + head * 64 + column;
        channels[0] = sum0[i] / mass[i]; channels[16] = sum1[i] / mass[i];
        channels[32] = sum2[i] / mass[i]; channels[48] = sum3[i] / mass[i];
      }
    }
  }
}
