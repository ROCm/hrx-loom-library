// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>

namespace {
struct AxisPlan {
  // Starts, end offsets, and signed fixed-point weights in destination order.
  loom::type::buffer<int> table;
  // Number of live weights after clipping the two borders.
  unsigned taps;
};

// Three-lobed Lanczos, evaluated at the source pixel center. Downsampling
// stretches this support by the source-to-destination ratio.
static double lanczos(double distance) {
  if (distance == 0.0) return 1.0;
  if (distance <= -3.0 || distance >= 3.0) return 0.0;
  constexpr double pi = 3.14159265358979323846;
  const double x = pi * distance;
  const double y = x / 3.0;
  return (__builtin_sin(x) / x) * (__builtin_sin(y) / y);
}
}  // namespace

// Fixed-point coefficients and byte rounding between axes reproduce the
// Pillow RGB8 Lanczos filter. One scratch row serves
// the whole axis; the device reads only the packed, quantized coefficients.
[[loom::symbol("text.image.lanczos_axis")]] AxisPlan lanczos_axis(unsigned source, unsigned target) {
  const double scale = double(source) / double(target);
  const double filter_scale = scale > 1.0 ? scale : 1.0;
  const double inverse = 1.0 / filter_scale, support = 3.0 * filter_scale;
  const unsigned diameter = 2 * unsigned(__builtin_ceil(support)) + 1;
  const unsigned maximum_taps = diameter < source ? diameter : source;
  auto* table = loom::buffer::alloca<int, loom::memory_space::private_>(loom::type::index(2 * target + 1 + target * maximum_taps));
  auto* scratch = loom::buffer::alloca<double, loom::memory_space::private_>(loom::type::index(maximum_taps));
  int* ends = table + target;
  int* weights = ends + target + 1;
  unsigned used = 0;
  ends[0] = 0;
  for (unsigned output = 0; output < target; ++output) {
    const double center = (double(output) + 0.5) * scale;
    const int left = int(center - support + 0.5);
    const unsigned start = left > 0 ? unsigned(left) : 0;
    const unsigned right = unsigned(center + support + 0.5);
    const unsigned end = right < source ? right : source;
    table[output] = int(start);
    double sum = 0.0;
    for (unsigned pixel = start; pixel < end; ++pixel) {
      const double weight = lanczos((double(pixel) + 0.5 - center) * inverse);
      scratch[pixel - start] = weight;
      sum += weight;
    }
    for (unsigned tap = 0; tap < end - start; ++tap) {
      const double fixed = (scratch[tap] / sum) * double(1u << 22);
      weights[used + tap] = int(fixed + (fixed >= 0 ? 0.5 : -0.5));
    }
    used += end - start;
    ends[output + 1] = int(used);
  }
  return {loom::buffer::root(table), used};
}
