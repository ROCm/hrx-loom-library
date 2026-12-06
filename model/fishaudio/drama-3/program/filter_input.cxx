// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace math = loom::scalar;

namespace {
constexpr unsigned threads = 64;
// The low three bits name the expression. Bit three selects an F16 store.
enum class Activation : unsigned { snake, add, layer_scale, gated_silu, convert };
constexpr unsigned activation_bits = 7;
constexpr unsigned f16_output = 8;

[[loom::inline]] unsigned first_lane() {
  return k::workgroup::id.x * threads + k::workitem::id.x;
}

[[loom::inline, loom::fastmath]] float snake(float value, float alpha) {
  float sine = math::sinf(alpha * value);
  return value + sine * sine / alpha;
}

[[loom::inline]] void store_activation(void* output, unsigned i, float value, bool narrow) {
  if (narrow) static_cast<_Float16*>(output)[i] = static_cast<_Float16>(value);
  else static_cast<float*>(output)[i] = value;
}

static inline fish::Configuration window_grid(unsigned rows, unsigned frames, unsigned width, unsigned retained) {
  unsigned workers = frames < retained ? retained : frames;
  return {{fish::linear_groups(rows, workers * width), 1, 1}, {threads, 1, 1}};
}
}  // namespace

// Formula and destination width are uniform dispatch arguments shared by the
// encoder and decoder. Only the final store narrows the F32 calculation.
extern "C" [[loom::kernel(fish::linear_grid), loom::fastmath]] void fish_filter_point(const float* input, const float* parameter, const float* residual, void* output, const unsigned* cohort, unsigned elements, unsigned width, unsigned mode) {
  unsigned count = cohort[0] * elements;
  for (unsigned i = first_lane(); i < count; i += threads * k::workgroup::count.x) {
    float x = input[i];
    switch (static_cast<Activation>(mode & activation_bits)) {
      case Activation::snake: x = snake(x, parameter[i % width]); break;
      case Activation::add: x += parameter[i]; break;
      case Activation::layer_scale: x = x * parameter[i % width] + residual[i]; break;
      case Activation::gated_silu: x = x / (1.0f + math::expf(-x)) * parameter[i]; break;
      case Activation::convert: break;
    }
    store_activation(output, i, x, (mode & f16_output) != 0);
  }
}

// This checkpoint uses erf-based GELU. Keeping it separate limits that target
// math requirement to programs which actually evaluate GELU.
extern "C" [[loom::kernel(fish::linear_grid), loom::fastmath]] void fish_filter_gelu(const float* input, void* output, const unsigned* cohort, unsigned elements, unsigned output_bytes) {
  unsigned count = cohort[0] * elements;
  for (unsigned i = first_lane(); i < count; i += threads * k::workgroup::count.x) {
    float x = input[i];
    store_activation(output, i, 0.5f * x * (1.0f + math::erff(x * 0.7071067811865475f)), output_bytes == sizeof(_Float16));
  }
}

// The window is [previous F16 samples, current Snake outputs]. The workers
// for the final retained frames also own the corresponding old ring cells.
// Each publishes the old sample to the window before replacing that cell.
extern "C" [[loom::kernel(window_grid), loom::fastmath]] void fish_snake_window(const float* input, const float* alpha, const unsigned* members, _Float16* history, _Float16* window, const unsigned* cohort, unsigned frames, unsigned width, unsigned retained, unsigned input_rate, unsigned slot_stride) {
  unsigned workers = frames < retained ? retained : frames;
  unsigned tail = workers - retained;
  unsigned span = retained + frames;
  unsigned count = cohort[0] * workers * width;
  for (unsigned i = first_lane(); i < count; i += threads * k::workgroup::count.x) {
    unsigned row = i / width, channel = i % width;
    unsigned frame = row % workers, member = row / workers;
    unsigned cell = 0;
    if (frame >= tail) {
      unsigned prefix = frame % retained;
      unsigned position = members[2 * member + 1] * input_rate;
      unsigned lookback = retained - prefix;
      bool valid = position >= lookback;
      unsigned slot = valid ? (position - lookback) % retained : position + prefix;
      cell = members[2 * member] * slot_stride + slot * width + channel;
      window[(member * span + prefix) * width + channel] = valid ? history[cell] : static_cast<_Float16>(0);
    }
    if (frame < frames) {
      float value = input[(member * frames + frame) * width + channel];
      _Float16 sample = static_cast<_Float16>(snake(value, alpha[channel]));
      window[(member * span + retained + frame) * width + channel] = sample;
      if (frame >= tail) history[cell] = sample;
    }
  }
}
