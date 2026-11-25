// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "vision_geometry.h"
#include <loomcxx/math.h>

namespace kernel = loom::kernel;
namespace vision = inkling::vision;
namespace approximate = loom::scalar::approximate;
using vision::element_grid;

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
  unsigned values = vision::encoder_rows(merged_rows) * 1024;
  for (unsigned i = vision::first_element(); i < values; i += vision::element_stride()) hidden[i] += update[i] * gain[i % 1024];
}

[[loom::kernel(element_grid)]] void inkling_vision_gelu(const unsigned* merged_rows, unsigned encoder, float* activation) {
  unsigned rows = encoder ? vision::encoder_rows(merged_rows) : merged_rows[0];
  for (unsigned i = vision::first_element(); i < rows * 4096; i += vision::element_stride()) {
    float x = activation[i];
    activation[i] = 0.5f * x * (1.0f + approximate::erff(x * 0.7071067811865475f));
  }
}

// The class row participates in attention. Only spatial rows enter the
// final projection, in top-left, top-right, bottom-left, bottom-right order.
[[loom::kernel(element_grid)]] void inkling_vision_merge(const unsigned* merged_rows, const float* hidden, const vision::Byte* batch, float* output) {
  unsigned columns = vision::patch_axis(vision::image_plane(batch).width);
  for (unsigned i = vision::first_element(); i < merged_rows[0] * 4096; i += vision::element_stride()) {
    unsigned tile = i / 4096, quadrant = (i / 1024) % 4;
    unsigned y = (tile / (columns / 2)) * 2 + quadrant / 2, x = (tile % (columns / 2)) * 2 + quadrant % 2;
    output[i] = hidden[(1 + y * columns + x) * 1024 + i % 1024];
  }
}
