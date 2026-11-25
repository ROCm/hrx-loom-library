// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/vision/patch_grid.h"
#include "vision_geometry.h"
#include <loomcxx/math.h>

namespace kernel = loom::kernel;
namespace image = inkling::vision;
namespace approximate = loom::scalar::approximate;
using image::element_grid;

static kernel::configuration norm_grid(unsigned rows) { return {{rows, 1, 1}, {64, 1, 1}}; }

[[loom::kernel(norm_grid)]] void inkling_vision_norm(const float* input, const float* gain, const float* bias, float* output) {
  unsigned base = unsigned(kernel::workgroup::id.x) * 1024, lane = kernel::workitem::id.x;
  float sum = 0.0f, squares = 0.0f;
  for (unsigned channel = lane; channel < 1024; channel += 64) sum += input[base + channel];
  float mean = kernel::workgroup::reduce::addf(sum) * (1.0f / 1024);
  for (unsigned channel = lane; channel < 1024; channel += 64) {
    float centered = input[base + channel] - mean;
    squares += centered * centered;
  }
  float inverse = approximate::rsqrtf(kernel::workgroup::reduce::addf(squares) * (1.0f / 1024) + 1.e-5f);
  for (unsigned channel = lane; channel < 1024; channel += 64)
    output[base + channel] = (input[base + channel] - mean) * inverse * gain[channel] + bias[channel];
}

[[loom::kernel(element_grid)]] void inkling_vision_residual(const unsigned* merged_rows, float* hidden, const float* update, const float* gain) {
  unsigned values = image::encoder_rows(merged_rows) * 1024;
  for (unsigned i = image::first_element(); i < values; i += image::element_stride()) hidden[i] += update[i] * gain[i % 1024];
}

[[loom::kernel(element_grid)]] void inkling_vision_gelu(const unsigned* merged_rows, unsigned encoder, float* activation) {
  unsigned rows = encoder ? image::encoder_rows(merged_rows) : merged_rows[0];
  for (unsigned i = image::first_element(); i < rows * 4096; i += image::element_stride()) {
    float x = activation[i];
    activation[i] = 0.5f * x * (1.0f + approximate::erff(x * 0.7071067811865475f));
  }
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
