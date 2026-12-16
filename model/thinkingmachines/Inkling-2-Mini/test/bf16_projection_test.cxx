// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/check.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/view.h>
#include "motif/linear/bf16_projection.h"

namespace projection = linear::bf16;
namespace check = loom::check;
using BF16 = std::bfloat16_t;
template <class T> using Buffer = loom::type::buffer<T>;

// A partial K packet group, a partial output tile, and distinct input origins.
constexpr unsigned width = 304, columns = 19, capacity = 66;
constexpr unsigned input_prefix = 16, weight_prefix = 32;

LOOM_TEMPLATE_DECL("inkling.matrix.wmma16") bool has_wave_matrix();

[[loom::config("projection.scores")]] const bool score_logits = false;

static loom::kernel::configuration configure(unsigned groups) {
  return {{groups, 1, 1}, {4 * loom::target::subgroup::size(), 1, 1}};
}

[[loom::kernel(configure)]]
void project(const BF16* input, const BF16* weight, Buffer<BF16> rounded, Buffer<float> scores, unsigned rows) {
  auto x = reinterpret_cast<const projection::Operand*>(input + input_prefix);
  auto w = reinterpret_cast<const projection::Operand*>(weight + weight_prefix);
  if (score_logits) projection::project<width, columns>(rows, x, w, loom::buffer::cast<unsigned char>(scores), has_wave_matrix(), 30.0f);
  else projection::project<width, columns>(rows, x, w, loom::buffer::cast<unsigned char>(rounded), has_wave_matrix(), 0.0f);
}

static void reference(Buffer<BF16> input, Buffer<BF16> weight, Buffer<BF16> rounded, Buffer<float> scores, unsigned rows) {
  auto x = loom::buffer::view<input_prefix + capacity * width>(input, {}, loom::encoding::layout::dense<1>());
  auto w = loom::buffer::view<weight_prefix + columns * width>(weight, {}, loom::encoding::layout::dense<1>());
  auto y = loom::buffer::view<capacity * columns>(rounded, {}, loom::encoding::layout::dense<1>());
  auto z = loom::buffer::view<capacity * columns>(scores, {}, loom::encoding::layout::dense<1>());
  loom::assume(rows < capacity);
  for (unsigned row = 0; row < rows; ++row) {
    for (unsigned column = 0; column < columns; ++column) {
      float sum = 0.0f;
      for (unsigned k = 0; k < width; ++k) {
        sum += float(loom::view::load(x, input_prefix + row * width + k)) * float(loom::view::load(w, weight_prefix + column * width + k));
      }
      if (score_logits) loom::view::store(30.0f * loom::scalar::tanhf(sum / 30.0f), z, row * columns + column);
      else loom::view::store(BF16(sum), y, row * columns + column);
    }
  }
}

static unsigned live_rows(check::ordinal trial) {
  constexpr unsigned counts[] = {0, 1, 3, 4, 5, 16, 17, 32, 33, 65};
  return counts[static_cast<unsigned>(trial)];
}

LOOM_CHECK_SCENARIO(bf16_projection_rows) {
  check::trial<10>([](check::ordinal trial, check::entropy entropy) {
    const auto rows = check::generate<live_rows>(trial);
    const auto input = check::iota<input_prefix + capacity * width, BF16>(BF16(-0.5f), BF16(0.125f), 11);
    const auto weight = check::iota<weight_prefix + columns * width, BF16>(BF16(-0.75f), BF16(0.25f), 13);
    const auto rounded = check::fill<capacity * columns, BF16>(BF16(-77.0f));
    const auto scores = check::fill<capacity * columns, float>(-77.0f);
    check::compare<project, reference>(loom::kernel::workload(2u), input, weight, rounded, scores, rows, [&] {
      check::expect_bitwise(rounded, rounded);
      check::expect_approximate(scores, scores, 0.0001, 0.00001);
    });
  });
}
