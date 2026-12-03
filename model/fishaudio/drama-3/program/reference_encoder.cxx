// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <loomcxx/scalar.h>

namespace k = loom::kernel;
namespace math = loom::scalar;
namespace {
constexpr unsigned width = 1024;
constexpr unsigned books = 10;
}  // namespace

// A new upload can occupy any resident slot. Only the samples in the actual
// recording are present. The last acoustic frame uses a zero-padded suffix.
static fish::Configuration input_grid(fish::Cohort, unsigned groups, unsigned) { return {{groups, 1, 1}, {64, 1, 1}}; }

extern "C" [[loom::kernel(input_grid)]] void fish_voice_read(const float* request, const unsigned* spans, const unsigned* cohort, float* pcm, unsigned frames, unsigned row_stride) {
  for (unsigned i = k::workgroup::id.x * 64 + k::workitem::id.x; i < cohort[0] * frames; i += 64 * k::workgroup::count.x) {
    unsigned ordinal = i / frames, sample = i % frames;
    unsigned at = spans[ordinal * 4 + 1] * 2048 + sample;
    pcm[i] = at < spans[ordinal * 4 + 2] ? request[spans[ordinal * 4] * row_stride + at] : 0.0f;
  }
}

// The input projection has eight dimensions. Search normalized codewords and
// choose the lowest ordinal on ties. The unnormalized embedding still supplies
// the residual update for the next book. Each frame can finish independently.
extern "C" [[loom::kernel(fish::rows_xy)]] void fish_voice_nearest(const float* projected, const _Float16* vectors, unsigned short* ids, unsigned frames, unsigned entries, unsigned book) {
  unsigned row = k::workgroup::id.y * frames + k::workgroup::id.x;
  unsigned lane = k::workitem::id.x;
  float q[8], energy = 0.0f;
  for (unsigned d = 0; d < 8; ++d) {
    q[d] = projected[row * 8 + d];
    energy += q[d] * q[d];
  }
  float qnorm = energy > 0.0f ? 1.0f / math::sqrtf(energy) : 0.0f;
  for (unsigned d = 0; d < 8; ++d) q[d] *= qnorm;
  float best = -3.4e38f;
  unsigned choice = 0;
  for (unsigned entry = lane; entry < entries; entry += 64) {
    float score = 0.0f;
    for (unsigned d = 0; d < 8; ++d) score += q[d] * float(vectors[entry * 8 + d]);
    if (score > best) { best = score; choice = entry; }
  }
  LOOM_WORKGROUP float scores[64];
  LOOM_WORKGROUP unsigned winners[64];
  scores[lane] = best; winners[lane] = choice;
  k::workgroup::barrier();
  for (unsigned stride = 32; stride; stride >>= 1) {
    if (lane < stride) {
      float a = scores[lane], b = scores[lane + stride];
      if (b > a || (b == a && winners[lane + stride] < winners[lane])) {
        scores[lane] = b; winners[lane] = winners[lane + stride];
      }
    }
    k::workgroup::barrier();
  }
  if (!lane) ids[row * books + book] = static_cast<unsigned short>(winners[0]);
}

extern "C" [[loom::kernel(fish::rows_xy)]] void fish_voice_residual(const float* residual, const unsigned short* ids, const _Float16* codebook, const _Float16* weight, const _Float16* bias, float* result, unsigned frames, unsigned book) {
  unsigned channel = k::workgroup::id.x * 64 + k::workitem::id.x;
  unsigned row = k::workgroup::id.y;
  unsigned entry = ids[row * books + book];
  float sum = 0.0f;
  for (unsigned d = 0; d < 8; ++d) sum += float(weight[channel * 8 + d]) * float(codebook[entry * 8 + d]);
  result[row * width + channel] = residual[row * width + channel] - (sum + float(bias[channel]));
}
