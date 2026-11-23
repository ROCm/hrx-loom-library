// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_history.h"

#include <loomcxx/math.h>
#include <loomcxx/numeric.h>

namespace kernel = loom::kernel;
namespace approx = loom::scalar::approximate;
using BFloat = std::bfloat16_t;
using Float4 = float __attribute__((ext_vector_type(4)));
using Size = __SIZE_TYPE__;

constexpr unsigned key_heads = 8;
constexpr unsigned query_heads = 24;
constexpr unsigned head_width = 128;
constexpr unsigned relative_width = 16;
constexpr unsigned key_width = key_heads * head_width;
constexpr unsigned query_width = query_heads * head_width;
constexpr unsigned projected_width = 8576;
constexpr unsigned auxiliary_width = query_heads + 2 * key_heads * 4;
constexpr unsigned threads = 32;

static kernel::configuration preparation_grid(unsigned rows, unsigned compute_units) {
  unsigned stripes = rows < 256 ? rows : 256;
  unsigned resident = 8 * compute_units;
  return {{key_heads + query_heads, stripes < resident ? stripes : resident, 1}, {threads, 1, 1}};
}

LOOM_INLINE static float squared_norm(Float4 values) {
  Float4 squares = values * values;
  return kernel::workgroup::reduce::addf(squares[0] + squares[1] + squares[2] + squares[3]);
}

LOOM_INLINE static float clip_scale(float squares, float limit) {
  float norm = approx::sqrtf(squares) + 1.e-6f;
  return norm > limit ? limit / norm : 1.f;
}

// The four channels in each of 32 lanes share one signed-byte scale. A
// power of two makes every decoded byte exact in BF16. The minimum also
// survives storing the scale in FP16 when the head is published.
LOOM_INLINE static float head_scale(Float4 rounded) {
  float magnitude = 0.f;
  [[loom::unroll]] for (unsigned part = 0; part < 4; ++part)
    magnitude = loom::scalar::maxnumf(magnitude, __builtin_fabsf(rounded[part]));
  float peak = kernel::workgroup::reduce::maxnumf(magnitude);
  float needed = loom::scalar::maxnumf(peak / 127.f, 0x1p-24f);
  unsigned power = (__builtin_bit_cast(unsigned, needed) + 0x007fffffu) & 0x7f800000u;
  return __builtin_bit_cast(float, power);
}

// Keep the rounded operand floating until its consumers split. BF16 prompt
// operands retain the sign of rounded zero. The integer dot uses byte zero.
LOOM_INLINE static float signed_code(float value, float reciprocal) {
  return loom::scalar::minnumf(127.f, loom::scalar::maxnumf(-127.f, loom::scalar::roundevenf(value * reciprocal)));
}

// Projection rows and history rows have different pitches. The first row in
// each request span selects which earlier taps still live in the history ring.
LOOM_INLINE static float convolve(const BFloat* projection, const BFloat* history, ConvolutionGeometry geometry, const float* weights, const BFloat* taps, unsigned position, Size row, unsigned first, unsigned channel, bool full) {
  float sum = float(projection[row * projected_width + channel]);
  [[loom::unroll]] for (unsigned lag = 0; lag < 4; ++lag) {
    if (lag <= position) {
      float past = lag <= row - first ? float(projection[(row - lag) * projected_width + channel])
                                      : float(history[((position - lag) % geometry.positions) * geometry.channels + channel]);
      float weight = weights[channel * 4 + 3 - lag];
      if (full) weight += float(taps[lag]);
      sum += past * weight;
    }
  }
  return float(BFloat(sum * (full ? 1.f / 3.f : 0.4472135955f)));
}

// A workgroup owns one head and stripes its 128 channels across 32 lanes.
// Short packets distribute every row and head independently. Long packets
// revisit rows of the same head, reusing its weights on a bounded grid.
[[loom::kernel(preparation_grid)]] void inkling_attention_prepare(bool full, unsigned visit, const unsigned long long* origins, const unsigned* epoch, const unsigned* coordinates, const BFloat* projection, const BFloat* auxiliary, const float* key_taps, const float* value_taps, const float* query_scale, const float* relative_scale, const BFloat* history, BFloat* __restrict key_value, BFloat* __restrict query_relative) {
  unsigned head = kernel::workgroup::id.x;
  unsigned lane = kernel::workitem::id.x;
  Size first_row = kernel::workgroup::id.y;
  Size row_stride = kernel::workgroup::count.y;
  unsigned rows = epoch[0];
  if (head < key_heads) {
    auto geometry = inkling_target_convolution_geometry();
    for (Size row = first_row; row < rows; row += row_stride) {
      unsigned slot = coordinates[4 * row], position = coordinates[4 * row + 1], first = coordinates[4 * row + 2];
      unsigned start = position - unsigned(row - first);
      const BFloat* ring = history + inkling::history::readable_endpoint(origins, slot, start) + Size(visit) * geometry.positions * geometry.channels;
      const BFloat* taps = auxiliary + row * auxiliary_width + query_heads + head * 4;
      Float4 keys{}, values{};
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        unsigned column = lane + part * threads;
        unsigned channel = head * head_width + column;
        keys[part] = convolve(projection + query_width, ring, geometry, key_taps, taps, position, row, first, channel, full);
        values[part] = convolve(projection + query_width + key_width, ring + key_width, geometry, value_taps, taps + key_heads * 4, position, row, first, channel, full);
      }
      float key_gain = clip_scale(squared_norm(keys), 22.627416998f);
      float value_gain = approx::rsqrtf(squared_norm(values) / head_width + 1.e-6f);
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        keys[part] = float(BFloat(keys[part] * key_gain));
        values[part] = float(BFloat(values[part] * value_gain));
      }
      if (full) {
        float scale = head_scale(keys);
        float reciprocal = 1.f / scale;
        if (lane == 0) key_value[Size(rows) * 2 * key_width + row * key_heads + head] = BFloat(scale);
        [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
          keys[part] = signed_code(keys[part], reciprocal) * scale;
          // RMS normalization bounds each channel by sqrt(128). Scaling by
          // 32 uses E4M3's range without overflowing a finite normalized V.
          auto code = loom::convert<loom::type::float8_e4m3fn_t>(values[part] * 32.f);
          values[part] = loom::convert<float>(code) * (1.f / 32.f);
        }
      }
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        unsigned column = lane + part * threads;
        Size index = row * (2 * key_width) + head * head_width + column;
        key_value[index] = BFloat(keys[part]);
        key_value[index + key_width] = BFloat(values[part]);
      }
    }
  } else {
    unsigned query = head - key_heads;
    for (Size row = first_row; row < rows; row += row_stride) {
      const BFloat* input = projection + row * projected_width;
      Float4 values{};
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        unsigned column = lane + part * threads;
        unsigned channel = query * head_width + column;
        values[part] = float(input[channel]) * query_scale[channel];
      }
      unsigned channel = query * relative_width + lane;
      float relative = lane < relative_width ? float(input[projected_width - query_heads * relative_width + channel]) * relative_scale[channel] : 0.f;
      float query_gain = clip_scale(squared_norm(values), 22.627416998f);
      float relative_gain = clip_scale(kernel::workgroup::reduce::addf(relative * relative), 8.f);
      unsigned position = coordinates[4 * row + 1];
      float stretch = full && position >= 8192 ? 1.f + 0.1f * approx::logf((float(position) + 1.f) / 8192.f) : 1.f;
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part)
        values[part] = float(BFloat(float(BFloat(values[part] * query_gain)) * stretch));
      if (full) {
        float scale = head_scale(values);
        float reciprocal = 1.f / scale;
        Size heads = Size(rows) * query_heads, index = row * query_heads + query;
        auto* codes = reinterpret_cast<signed char*>(query_relative + heads * (head_width + relative_width));
        [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
          float code = signed_code(values[part], reciprocal);
          codes[index * head_width + lane + part * threads] = static_cast<signed char>(code);
          values[part] = code * scale;
        }
        if (lane == 0) reinterpret_cast<BFloat*>(codes + heads * head_width)[index] = BFloat(scale);
      }
      BFloat* output = query_relative + (row * query_heads + query) * (head_width + relative_width);
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        unsigned column = lane + part * threads;
        output[column] = BFloat(values[part]);
      }
      if (lane < relative_width) output[head_width + lane] = BFloat(float(BFloat(relative * relative_gain)) * stretch);
    }
  }
}
