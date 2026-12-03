// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace m = loom::scalar;

namespace {
constexpr unsigned threads = 64;
constexpr unsigned dim = 256;
constexpr unsigned queries = 16;
constexpr unsigned groups = 2;
constexpr unsigned query_width = queries * dim;
constexpr unsigned kv_width = groups * dim;

k::configuration launch(unsigned x, unsigned rows, unsigned z) {
  return {{x, rows, z}, {threads, 1, 1}};
}

// Both networks rotate the first 64 components. Qwen pairs its two halves.
// The acoustic transformer pairs neighbors. The remaining 192 lanes pass through.
[[loom::inline]] float rotated(const float* input, const float* scale, unsigned channel,
                               float inverse, unsigned position, bool interleaved) {
  float value = input[channel] * inverse * (1.0f + scale[channel]);
  if (channel >= 64) return value;
  unsigned pair = interleaved ? channel / 2 : channel % 32;
  bool second = interleaved ? (channel & 1) != 0 : channel >= 32;
  unsigned peer = interleaved ? channel ^ 1 : channel ^ 32;
  float neighbor = input[peer] * inverse * (1.0f + scale[peer]);
  float angle = float(position) * m::approximate::expf(float(pair) * -0.5036904890924475f);
  return value * m::approximate::cosf(angle) + (second ? neighbor : -neighbor) * m::approximate::sinf(angle);
}
}

#define FISH_KERNEL extern "C" [[loom::kernel(launch), loom::fastmath]]

// The Qwen projection interleaves Q and gate per head. The acoustic tower groups
// all queries before all gates. Publish Q and K after normalization and rotary,
// V as supplied, and preserve the gate for the attention output. Each attention
// layer owns a slice of the shared KV store. The first two row fields are slot
// and absolute position. slot_stride counts F16 elements between resident slots.
FISH_KERNEL void fish_attention_prepare(const float* q_projection, const float* k_projection,
    const float* v_projection, const float* q_scale, const float* k_scale,
    const unsigned* rows, float* queries_and_gate, _Float16* cache,
    unsigned context, unsigned slot_stride, unsigned layer, unsigned acoustic) {
  unsigned head = k::workgroup::id.x;
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  unsigned slot = rows[4 * row];
  unsigned position = rows[4 * row + 1];
  bool is_query = head < queries;
  unsigned h = is_query ? head : head - queries;
  unsigned base = row * (acoustic ? 2 * query_width + 2 * kv_width : 2 * query_width);
  unsigned q_at = base + h * (acoustic ? dim : 2 * dim);
  unsigned key_at = acoustic ? base + 2 * query_width + h * dim : row * kv_width + h * dim;
  const float* input = is_query ? q_projection + q_at : k_projection + key_at;
  const float* scale = is_query ? q_scale : k_scale;
  float square = 0.0f;
  for (unsigned d = lane; d < dim; d += threads) square += input[d] * input[d];
  float inverse = m::approximate::rsqrtf(k::workgroup::reduce::addf(square) / float(dim) + 1.0e-6f);
  for (unsigned d = lane; d < dim; d += threads) {
    float value = rotated(input, scale, d, inverse, position, acoustic != 0);
    if (is_query) {
      unsigned target = row * (2 * query_width) + h * dim + d;
      queries_and_gate[target] = value;
      queries_and_gate[target + query_width] = q_projection[q_at + (acoustic ? query_width : dim) + d];
    } else {
      unsigned target = slot * slot_stride + (layer * context + position) * (2 * kv_width) + h * dim + d;
      cache[target] = _Float16(value);
      unsigned v_at = acoustic ? key_at + kv_width : key_at;
      cache[target + kv_width] = _Float16(v_projection[v_at + d]);
    }
  }
}

// One group owns a complete head. The online log-sum-exp visits each visible
// key once, works across restored request slots, and uses constant scratch.
FISH_KERNEL void fish_attention_apply(const unsigned* rows, const float* queries_and_gate,
    const _Float16* cache, float* output, unsigned context, unsigned slot_stride, unsigned layer) {
  unsigned head = k::workgroup::id.x;
  unsigned row = k::workgroup::id.y;
  unsigned lane = k::workitem::id.x;
  unsigned position = rows[4 * row + 1];
  unsigned kv_head = head / (queries / groups);
  unsigned cache_base = rows[4 * row] * slot_stride + layer * context * (2 * kv_width) + kv_head * dim;
  unsigned q_at = row * (2 * query_width) + head * dim + lane;
  float q[4], acc[4] = {};
  [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) q[i] = queries_and_gate[q_at + i * threads];
  float maximum = -__builtin_inff();
  float mass = 0.0f;
  for (unsigned time = 0; time <= position; ++time) {
    unsigned at = cache_base + time * (2 * kv_width) + lane;
    float partial = 0.0f;
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) partial += q[i] * float(cache[at + i * threads]);
    float score = k::workgroup::reduce::addf(partial) * 0.0625f;
    float next = m::maximumf(maximum, score);
    float rescale = m::approximate::expf(maximum - next);
    float weight = m::approximate::expf(score - next);
    [[loom::unroll]] for (unsigned i = 0; i < 4; ++i)
      acc[i] = acc[i] * rescale + weight * float(cache[at + kv_width + i * threads]);
    mass = mass * rescale + weight;
    maximum = next;
  }
  [[loom::unroll]] for (unsigned i = 0; i < 4; ++i) {
    unsigned d = i * threads;
    output[row * query_width + head * dim + lane + d] =
        acc[i] / mass * m::approximate::logisticf(queries_and_gate[q_at + query_width + d]);
  }
}
#undef FISH_KERNEL
