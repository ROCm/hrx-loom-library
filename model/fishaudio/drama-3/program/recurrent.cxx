// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <stdfloat>
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace m = loom::scalar;
namespace a = loom::scalar::approximate;

namespace {
constexpr unsigned threads = 64;
constexpr unsigned width = 128;
constexpr unsigned value_heads = 32;
constexpr unsigned value_width = value_heads * width;
constexpr unsigned channels = 8192;
}  // namespace
#define FISH_KERNEL(grid) extern "C" [[loom::kernel(fish::grid), loom::fastmath]]

// Compact rows belonging to a request are contiguous. Each row carries slot,
// absolute position, time within this offered span, and span length. The input
// tail stays indexed by resident slot across repacking. slot_stride counts F32
// elements between the starts of two independently backed slots.
// A prediction cohort has one row per slot. Its lane owns the history for
// its channels and can replace the oldest tap after reading it. A prompt can
// contain several rows for one slot, so its tail is published separately.
template<bool Publish, class History>
[[loom::inline, loom::fastmath]] static void filter_channels(const unsigned* rows, const float* qkv, const _Float16* taps,
    History* history, float* result, unsigned layer, unsigned slot_stride) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  unsigned slot = rows[row * 4];
  unsigned pos = rows[row * 4 + 1];
  unsigned within = Publish ? 0u : rows[row * 4 + 2];
  for (unsigned head = k::workgroup::id.x; head < channels / width; head += k::workgroup::count.x) {
    float values[2];
    float square = 0.0f;
    [[loom::unroll]] for (unsigned i = 0; i < 2; ++i) {
      unsigned c = head * width + lane + i * threads;
      float sum = 0.0f;
      [[loom::unroll]] for (unsigned delay = 0; delay < 4; ++delay) {
        if (delay <= pos) {
          float x = delay <= within ? qkv[(row - delay) * channels + c]
               : history[slot * slot_stride + (layer * 3 + (pos - delay) % 3) * channels + c];
          sum += x * float(taps[4 * c + 3 - delay]);
        }
      }
      if constexpr (Publish) {
        unsigned at = slot * slot_stride + (layer * 3 + pos % 3) * channels + c;
        history[at] = qkv[row * channels + c];
      }
      values[i] = a::siluf(sum);
      square += values[i] * values[i];
    }
    float scale = 1.0f;
    if (head < 32) {
      float norm = k::workgroup::reduce::addf(square);
      scale = a::rsqrtf(m::maximumf(norm, 1.0e-12f));
      if (head < 16) scale *= 0.08838834764831845f;
    }
    [[loom::unroll]] for (unsigned i = 0; i < 2; ++i)
      result[row * channels + head * width + lane + i * threads] = values[i] * scale;
  }
}

FISH_KERNEL(row_panels) void fish_gdn_convolve(const unsigned* rows, const float* qkv, const _Float16* taps,
    const float* history, float* result, unsigned layer, unsigned slot_stride) {
  filter_channels<false>(rows, qkv, taps, history, result, layer, slot_stride);
}

// Only the last three rows of each span survive in the causal filter.
FISH_KERNEL(rows_xy) void fish_gdn_publish_tail(const unsigned* spans, const float* qkv, float* history, unsigned layer, unsigned slot_stride) {
  unsigned channel = k::workgroup::id.x * threads + k::workitem::id.x;
  const unsigned* span = spans + k::workgroup::id.y * 4;
  unsigned slot = span[0], absolute = span[1], begin = span[2], count = span[3];
  for (unsigned i = count > 3 ? count - 3 : 0; i < count; ++i) {
    unsigned target = slot * slot_stride + (layer * 3 + (absolute + i) % 3) * channels;
    history[target + channel] = qkv[(begin + i) * channels + channel];
  }
}

[[loom::inline, loom::fastmath]] static void compute_row_gates(const float* alpha, const float* beta, const std::bfloat16_t* a_log,
    const std::bfloat16_t* bias, float* gates) {
  unsigned head = k::workitem::id.x;
  unsigned row = k::workgroup::id.y;
  if (head < value_heads) {
    unsigned at = row * value_heads + head;
    gates[2 * at] = a::expf(-a::softplusf(alpha[at] + float(bias[head])) * a::expf(float(a_log[head])));
    gates[2 * at + 1] = a::logisticf(beta[at]);
  }
}

FISH_KERNEL(rows_xy) void fish_gdn_gates(const float* alpha, const float* beta, const std::bfloat16_t* a_log,
    const std::bfloat16_t* bias, float* gates) {
  compute_row_gates(alpha, beta, a_log, bias, gates);
}

FISH_KERNEL(row_panels) void fish_gdn_filter_step(const unsigned* rows, const float* qkv, const _Float16* taps,
    float* history, float* result, unsigned layer, unsigned slot_stride,
    const float* alpha, const float* beta, const std::bfloat16_t* a_log, const std::bfloat16_t* bias, float* gates) {
  // One workgroup covers all 32 gates for the row.
  if (k::workgroup::id.x == 0) compute_row_gates(alpha, beta, a_log, bias, gates);
  filter_channels<true>(rows, qkv, taps, history, result, layer, slot_stride);
}

FISH_KERNEL(row_panels) void fish_gdn_output(const float* answer, const float* z, const std::bfloat16_t* gamma, float* output) {
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  for (unsigned head = k::workgroup::id.x; head < value_heads; head += k::workgroup::count.x) {
    unsigned base = row * value_width + head * width;
    float x = answer[base + lane], y = answer[base + lane + threads];
    float square = k::workgroup::reduce::addf(x * x + y * y);
    float inverse = a::rsqrtf(square / float(width) + 1.0e-6f);
    output[base + lane] = (x * inverse * float(gamma[lane])) * a::siluf(z[base + lane]);
    output[base + lane + threads] = (y * inverse * float(gamma[lane + threads])) * a::siluf(z[base + lane + threads]);
  }
}
#undef FISH_KERNEL
