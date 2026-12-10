// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/tensor/head_pair.h"
#include "motif/vision/matrix_attention.h"
#include "vision_geometry.h"

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using Half = std::float16_t;
using Half2 = Half __attribute__((ext_vector_type(2)));
using attention::Pair;

static kernel::configuration pack_grid(unsigned patches, unsigned units) {
  unsigned tiles = (patches + 15) / 16;
  unsigned workers = 4 * units;
  return {{16 * tiles < workers ? 16 * tiles : workers, 1, 1}, {128, 1, 1}};
}

// Q, K, and V are [patch, head, channel] in window order. Rotary positions
// use one-based raster coordinates. Each half-head has 24 adjacent pairs
// with the same frequencies. Padded rows initialize all three matrix planes.
[[loom::kernel(pack_grid)]] void muse_vision_pack(const unsigned* grid, const Pair* query, const Pair* key, const Pair* value, Half* packed) {
  unsigned columns = grid[0], height = grid[1], rows = columns * height;
  unsigned tiles = (rows + 15) / 16;
  unsigned plane_elements = 16 * tiles * 16 * 96;
  for (unsigned row = kernel::workgroup::id.x; row < 16 * tiles; row += unsigned(kernel::workgroup::count.x)) {
    unsigned x = 0, y = 0;
    if (row < rows) {
      auto window = muse::vision::window(row, columns, height);
      x = 1 + window.x + (row - window.first) % window.width;
      y = 1 + window.y + (row - window.first) / window.width;
    }
    for (unsigned i = kernel::workitem::id.x; i < 16 * 48; i += 128) {
      unsigned head = i / 48, pair = i % 48;
      Pair q{}, k{}, v{};
      if (row < rows) {
        // log2(10000) / 24 sets the inverse frequencies of one 48-wide axis.
        float angle = float(pair < 24 ? x : y) * approximate::exp2f(-float(pair % 24) * 0.553654682481227f);
        float cosine = approximate::cosf(angle), sine = approximate::sinf(angle);
        Pair q0 = query[row * 768 + i], k0 = key[row * 768 + i];
        q = attention::rotate_pair(q0[0], q0[1], cosine, sine);
        k = attention::rotate_pair(k0[0], k0[1], cosine, sine);
        v = value[row * 768 + i];
      }
      unsigned tile = (head * tiles + row / 16) * 16 * 96;
      unsigned element = tile + (row % 16) * 96 + 2 * pair;
      *reinterpret_cast<Half2*>(packed + element) = loom::convert<Half2>(q);
      *reinterpret_cast<Half2*>(packed + plane_elements + element) = loom::convert<Half2>(k);
      unsigned transposed = 2 * plane_elements + tile + 32 * pair + row % 16;
      packed[transposed] = Half(v[0]);
      packed[transposed + 16] = Half(v[1]);
    }
  }
}

static kernel::configuration attention_grid(unsigned rows, unsigned units) {
  return vision::attention::grid(rows, 16, units);
}

// Every window except the final corner has a full 32-patch dimension, so a
// sixteen-query tile never straddles a window. Global layers read all keys
// in the same order and require the same packed representation.
[[loom::kernel(attention_grid)]] void muse_vision_attention(const unsigned* grid, unsigned global, const Half* packed, float* output) {
  unsigned columns = grid[0], height = grid[1], rows = columns * height, tiles = (rows + 15) / 16;
  unsigned head = kernel::workgroup::id.y;
  unsigned first = 4 * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = 4 * unsigned(kernel::workgroup::count.x);
  for (unsigned tile = first; tile < tiles; tile += stride) {
    unsigned begin = 0, end = rows;
    if (!global) {
      auto window = muse::vision::window(tile * 16, columns, height);
      begin = window.first;
      end = window.end;
    }
    vision::attention::attend_tile<6>(packed + head * tiles * 1536, 16 * tiles * 1536, tile, begin, end, rows, 1536, 0.10206207261596575f, output + head * 96);
  }
}
