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

struct PreparedHead {
  // A coefficient times the scale is a BF16 prompt operand. Floating
  // coefficients retain the sign when a small value rounds to zero.
  Float4 coefficients;
  // Power of two shared by the head, or one for dense BF16.
  float scale;
};

LOOM_INLINE static PreparedHead prepare_head(Float4 input, float gain, bool compact) {
  Float4 rounded{};
  [[loom::unroll]] for (unsigned part = 0; part < 4; ++part)
    rounded[part] = float(BFloat(input[part] * gain));
  float scale = 1.f;
  if (compact) {
    float largest = 0.f;
    [[loom::unroll]] for (unsigned part = 0; part < 4; ++part)
      largest = loom::scalar::maxnumf(largest, __builtin_fabsf(rounded[part]));
    float peak = kernel::workgroup::reduce::maxnumf(largest);
    // Round up to a power of two that survives the FP16 page scale.
    float needed = loom::scalar::maxnumf(peak / 127.f, 0x1p-24f);
    unsigned exponent = (__builtin_bit_cast(unsigned, needed) + 0x007fffffu) & 0x7f800000u;
    scale = __builtin_bit_cast(float, exponent);
    float reciprocal = 1.f / scale;
    [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
      float code = loom::scalar::roundevenf(rounded[part] * reciprocal);
      rounded[part] = loom::scalar::minnumf(127.f, loom::scalar::maxnumf(-127.f, code));
    }
  }
  return {rounded, scale};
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
  bool compact = full && inkling::history::compact;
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
      auto key = prepare_head(keys, key_gain, compact);
      if (compact && lane == 0) key_value[Size(rows) * 2 * key_width + row * key_heads + head] = BFloat(key.scale);
      values = prepare_head(values, value_gain, false).coefficients;
      if (compact) {
        // RMS bounds each channel by sqrt(128). Multiplying by 32 uses
        // the upper E4M3 exponents while keeping finite values in range.
        [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
          auto code = loom::convert<loom::type::float8_e4m3fn_t>(values[part] * inkling::history::value_gain);
          values[part] = loom::convert<float>(code) * (1.f / inkling::history::value_gain);
        }
      }
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        unsigned column = lane + part * threads;
        Size index = row * (2 * key_width) + head * head_width + column;
        key_value[index] = BFloat(key.coefficients[part] * key.scale);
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
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        values[part] = float(BFloat(values[part] * query_gain));
      }
      auto prepared = prepare_head(values, stretch, compact);
      if (compact) {
        Size heads = Size(rows) * query_heads, index = row * query_heads + query;
        auto* codes = reinterpret_cast<signed char*>(query_relative + heads * (head_width + relative_width));
        [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
          codes[index * head_width + lane + part * threads] = static_cast<signed char>(prepared.coefficients[part]);
        }
        if (lane == 0) reinterpret_cast<BFloat*>(codes + heads * head_width)[index] = BFloat(prepared.scale);
      }
      BFloat* output = query_relative + (row * query_heads + query) * (head_width + relative_width);
      [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
        unsigned column = lane + part * threads;
        output[column] = BFloat(prepared.coefficients[part] * prepared.scale);
      }
      if (lane < relative_width) output[head_width + lane] = BFloat(float(BFloat(relative * relative_gain)) * stretch);
    }
  }
}
