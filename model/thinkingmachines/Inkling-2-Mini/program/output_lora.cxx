// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <stdfloat>

namespace kernel = loom::kernel;
using BFloat = std::bfloat16_t;
using Index = loom::type::index;

constexpr unsigned input_width = 3072;
constexpr unsigned output_width = 2304;
constexpr unsigned threads = 128;

static kernel::configuration output_rows(Index rows, unsigned compute_units) {
  unsigned count = static_cast<long long>(rows);
  unsigned resident = 8 * compute_units;
  return {{count < resident ? count : resident, 1, 1}, {threads, 1, 1}};
}

// A is [2, input_width] and B is [output_width, 2] in the adapter.
// One group reuses the same two rank coordinates across the entire output
// row. Only the updated projection crosses the BF16 publication boundary.
[[loom::kernel(output_rows)]] void inkling_output_lora(const unsigned* epoch, const BFloat* input, const float* a, const float* b, float strength, BFloat* projected) {
  unsigned lane = kernel::workitem::id.x;
  unsigned rows = epoch[0];
  for (unsigned row = kernel::workgroup::id.x; row < rows; row += unsigned(kernel::workgroup::count.x)) {
    float first = 0.f;
    float second = 0.f;
    for (unsigned channel = lane; channel < input_width; channel += threads) {
      float value = float(input[row * input_width + channel]);
      first += a[channel] * value;
      second += a[input_width + channel] * value;
    }
    float x = kernel::workgroup::reduce::addf(first);
    float y = kernel::workgroup::reduce::addf(second);
    for (unsigned channel = lane; channel < output_width; channel += threads) {
      unsigned destination = row * output_width + channel;
      float delta = b[2 * channel] * x + b[2 * channel + 1] * y;
      projected[destination] = BFloat(float(projected[destination]) + strength * delta);
    }
  }
}
