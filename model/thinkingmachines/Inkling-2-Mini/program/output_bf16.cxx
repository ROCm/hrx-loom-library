// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/target.h>
#include "motif/linear/bf16_projection.h"
#include "vocabulary.h"

namespace projection = linear::bf16;
namespace kernel = loom::kernel;
using projection::Index;
using projection::Operand;
using projection::Output;

LOOM_TEMPLATE_DECL("inkling.matrix.wmma16") bool inkling_has_wave_matrix();

[[loom::symbol("inkling_live_rows")]] Index live_rows(loom::type::buffer<const unsigned> count);

static kernel::configuration projection_grid(Index rows, unsigned units) {
  return {{rows > Index(0) ? units * 8 : 0, 1, 1}, {4 * loom::target::subgroup::size(), 1, 1}};
}

[[loom::kernel(projection_grid)]]
void inkling_bf16_vocab(loom::type::buffer<const unsigned> count, const Operand* active, const Operand* weights, Output scores) {
  projection::project<2304, inkling::vocabulary>(loom::index::cast<unsigned>(live_rows(count)), active, weights, scores, inkling_has_wave_matrix(), 30.0f);
}

// The draft needs the uncapped projection rounded to BF16 for its recurrent
// vocabulary correction. The target above retains capped FP32 scores.
[[loom::kernel(projection_grid)]]
void inkling_bf16_draft_vocab(loom::type::buffer<const unsigned> count, const Operand* features, const Operand* head, Output scores) {
  projection::project<2304, inkling::vocabulary>(loom::index::cast<unsigned>(live_rows(count)), features, head, scores, inkling_has_wave_matrix(), 0.0f);
}

// At preparation, [word,hidden] times [rank,hidden] transposed writes the
// derived [word,rank] rows in their final order.
[[loom::kernel(projection_grid)]]
void inkling_bf16_fold_matrix(unsigned words, const Operand* channels, const Operand* head, Output folded) {
  projection::project<2304, 256>(words, head, channels, folded, inkling_has_wave_matrix(), 0.0f);
}

[[loom::symbol("inkling_bf16_output_panels")]]
void inkling_bf16_output_panels(loom::type::buffer<const unsigned> count, const Operand* gated, const Operand* weights, Output output) {
  projection::project<3072, 2304>(loom::index::cast<unsigned>(live_rows(count)), gated, weights, output, inkling_has_wave_matrix(), 0.0f);
}
