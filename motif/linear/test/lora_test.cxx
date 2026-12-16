// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/linear/lora.h"
#include <loomcxx/check.h>
#include <loomcxx/view.h>

namespace check = loom::check;
using BF16 = std::bfloat16_t;
template <class T> using Buffer = loom::type::buffer<T>;

// Each row ends partway through a workgroup stripe. A third output row
// catches writes past the last live row.
constexpr unsigned inputs = 517, outputs = 259, rows = 2;

static loom::kernel::configuration configure(unsigned groups) {
  return {{groups, 1, 1}, {linear::lora::threads, 1, 1}};
}

[[loom::kernel(configure)]]
void update(const BF16* input, const float* a, const float* b, BF16* projected) {
  linear::lora::rank_one<inputs, outputs, 1>(rows, nullptr, input, a, b, 0.5f, projected);
}

static void reference(Buffer<BF16>, Buffer<float>, Buffer<float>, Buffer<BF16> projected) {
  auto y = loom::buffer::view<(rows + 1) * outputs>(projected, {}, loom::encoding::layout::dense<1>());
  // Each of the input columns contributes 0.25 * 1. The update adds
  // 0.5 * 8 times that coordinate to an initial projection of -1.
  for (unsigned i = 0; i < rows * outputs; ++i) loom::view::store(BF16(float(inputs) - 1.0f), y, i);
}

LOOM_CHECK_SCENARIO(partial_stripes) {
  check::trial<1>([](check::ordinal, check::entropy) {
    const auto x = check::fill<rows * inputs, BF16>(BF16(0.25f));
    const auto a = check::fill<inputs, float>(1.0f);
    const auto b = check::fill<outputs, float>(8.0f);
    const auto y = check::fill<(rows + 1) * outputs, BF16>(BF16(-1.0f));
    check::compare<update, reference>(loom::kernel::workload(1u), x, a, b, y, [&] {
      check::expect_bitwise(y, y);
    });
  });
}
