// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "cohort.h"
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

namespace k = loom::kernel;
namespace m = loom::scalar;
using Buffer = loom::type::buffer<unsigned char>;
using Index = loom::type::index;
using Offset = loom::type::offset;
constexpr unsigned selected = 8;

// Separate projections store ranks a full output row apart. A fused workgroup
// stores the eight values for one channel next to each other. Both accumulate
// the ranks in model order before adding the shared expert and the skip input.
[[loom::symbol("fish_mix_expert_column"), loom::inline, loom::fastmath]]
float mix_expert_column(Buffer scores, Offset scores_at, Buffer values, Offset first, Index rank_stride,
                        float shared, float shared_gate, float residual) {
  auto weights = loom::buffer::view<8>(loom::buffer::cast<const float>(scores), scores_at, {});
  float sum = 0.0f;
  [[loom::unroll]] for (unsigned rank = 0; rank < selected; ++rank) {
    Offset at = first + loom::index::scale(Index{rank} * rank_stride, Offset{sizeof(float)});
    auto value = loom::buffer::view<1>(loom::buffer::cast<const float>(values), at, {});
    sum += value[0] * weights[rank];
  }
  return residual + (sum + m::approximate::logisticf(shared_gate) * shared);
}

extern "C" [[loom::kernel(fish::row_panels), loom::fastmath]]
void fish_expert_mix(const float* residual, Buffer projected, Buffer scores, const float* shared, const float* shared_gate, float* output) {
  constexpr unsigned hidden = 2048;
  constexpr unsigned threads = 64;
  unsigned row = k::workgroup::id.y;
  Offset weights_at = loom::index::scale(Index{row}, Offset{selected * sizeof(float)});
  unsigned first = k::workgroup::id.x * threads + k::workitem::id.x;
  for (unsigned column = first; column < hidden; column += k::workgroup::count.x * threads) {
    unsigned at = row * hidden + column;
    Offset projected_at = loom::index::scale(Index{row * selected * hidden + column}, Offset{sizeof(float)});
    output[at] = mix_expert_column(scores, weights_at, projected, projected_at, Index{hidden}, shared[at], shared_gate[row], residual[at]);
  }
}
