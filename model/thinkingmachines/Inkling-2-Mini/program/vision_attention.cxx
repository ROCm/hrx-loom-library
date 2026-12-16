// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/tensor/head_pair.h"
#include "motif/vision/matrix_attention.h"
#include "vision_geometry.h"
#include <loomcxx/math.h>
#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
namespace image = inkling::vision;
using image::element_grid;
using Half = std::float16_t;
using Float2 = attention::Pair;
using Half2 = Half __attribute__((ext_vector_type(2)));

static kernel::configuration attention_grid(unsigned rows, unsigned units) {
  return vision::attention::grid(rows, 16, units);
}

// Each Q/K tile holds sixteen 64-channel rows. V is transposed within
// the same tile at publication. All three planes reuse the FFN workspace.
[[loom::kernel(element_grid)]] void inkling_vision_pack(const unsigned* merged_rows, const image::Byte* batch, const Float2* query, const Float2* key, const Float2* value, Half* packed) {
  unsigned rows = image::encoder_rows(merged_rows), tiles = (rows + 15) / 16;
  unsigned plane_elements = 16 * tiles * 1024, columns = image::patch_axis(image::image_plane(batch).width);
  for (unsigned i = image::first_element(); i < 16 * tiles * 512; i += image::element_stride()) {
    unsigned row = i / 512, head = (i / 32) % 16, pair = i % 32;
    unsigned tile = (head * tiles + row / 16) * 1024;
    Float2 q{}, k{}, v{};
    if (row < rows) {
      unsigned coordinate = row ? 1 + (pair < 16 ? (row - 1) % columns : (row - 1) / columns) : 0;
      float angle = float(coordinate) * approximate::exp2f(-float(pair % 16) * 0.8304820237218406f);
      float cosine = approximate::cosf(angle), sine = approximate::sinf(angle);
      Float2 query_pair = query[i];
      q = attention::rotate_pair(query_pair[0], query_pair[1], cosine, sine);
      Float2 key_pair = key[i];
      k = attention::rotate_pair(key_pair[0], key_pair[1], cosine, sine);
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

// Inkling attends to the class row and every live patch in the image.
[[loom::kernel(attention_grid)]] void inkling_vision_matrix_attention(const unsigned* merged_rows, const Half* packed, float* output) {
  unsigned rows = image::encoder_rows(merged_rows), tiles = (rows + 15) / 16;
  unsigned head = kernel::workgroup::id.y;
  unsigned first = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = 4 * unsigned(kernel::workgroup::count.x);
  for (unsigned tile = first; tile < tiles; tile += stride)
    vision::attention::attend_tile<4>(packed + head * tiles * 1024, 16 * tiles * 1024, tile, 0, rows, rows, 1024, 0.125f, output + head * 64);
}
