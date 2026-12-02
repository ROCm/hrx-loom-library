// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/vision/activations.h"
#include "motif/vision/patch_grid.h"
#include "vision_geometry.h"

namespace kernel = loom::kernel;
namespace image = inkling::vision;
using image::element_grid;

static kernel::configuration norm_grid(unsigned rows) { return {{rows, 1, 1}, {64, 1, 1}}; }

[[loom::kernel(norm_grid)]] void inkling_vision_norm(const float* input, const float* gain, const float* bias, float* output) {
  unsigned base = unsigned(kernel::workgroup::id.x) * 1024;
  vision::activation::layer_norm<1024, 64>(input + base, gain, bias, 1.e-5f, output + base);
}

[[loom::kernel(element_grid)]] void inkling_vision_residual(const unsigned* merged_rows, float* hidden, const float* update, const float* gain) {
  unsigned values = image::encoder_rows(merged_rows) * 1024;
  for (unsigned i = image::first_element(); i < values; i += image::element_stride()) hidden[i] += update[i] * gain[i % 1024];
}

[[loom::kernel(element_grid)]] void inkling_vision_gelu(const unsigned* merged_rows, unsigned encoder, float* activation) {
  unsigned rows = encoder ? image::encoder_rows(merged_rows) : merged_rows[0];
  for (unsigned i = image::first_element(); i < rows * 4096; i += image::element_stride())
    activation[i] = vision::activation::gelu_erf(activation[i]);
}

using FourChannels = float __attribute__((ext_vector_type(4)));

static kernel::configuration merge_grid(unsigned values, unsigned units) {
  unsigned groups = values / 512, limit = 4 * units;
  return {{groups < limit ? groups : limit, 1, 1}, {128, 1, 1}};
}

// Each group copies half of a 1,024-channel spatial patch. Its 128 lanes
// each move four consecutive channels and share the same source row.
// The class row participates in attention and is skipped in this projection.
[[loom::kernel(merge_grid)]] void inkling_vision_merge(const unsigned* merged_rows, const FourChannels* hidden, const image::Byte* batch, FourChannels* output) {
  unsigned columns = image::patch_axis(image::image_plane(batch).width);
  auto cells_per_row = loom::index::cast(columns / 2);
  unsigned lane = kernel::workitem::id.x;
  unsigned halves = merged_rows[0] * 8;
  for (unsigned half = kernel::workgroup::id.x; half < halves; half += unsigned(kernel::workgroup::count.x)) {
    auto patch = vision::patch::position_2x2(loom::index::cast(half / 2), cells_per_row);
    unsigned row = 1 + loom::index::cast<unsigned>(patch.row) * columns + loom::index::cast<unsigned>(patch.column);
    output[half * 128 + lane] = hidden[row * 256 + (half % 2) * 128 + lane];
  }
}
