// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "epoch.h"
#include "vocabulary.h"

namespace kernel = loom::kernel;

static kernel::configuration span_grid(unsigned spans, unsigned compute_units) {
  unsigned resident = 8 * compute_units;
  return {{spans < resident ? spans : resident, 1, 1}, {128, 1, 1}};
}

// A verification span scores every input. A prompt can request only its
// successor, or can advance the cache without requesting a score. In all
// three cases the selected inputs form a suffix of the span.
[[loom::kernel(span_grid)]] void inkling_unpack(const inkling::Epoch* epoch, inkling::Coordinate* coordinates, inkling::ScoreRow* selected) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned i = kernel::workgroup::id.x; i < epoch->spans; i += unsigned(kernel::workgroup::count.x)) {
    const auto& span = epoch->span(i);
    unsigned first_scored = span.length - span.scores();
    unsigned end = span.position + span.length;
    for (unsigned offset = lane; offset < span.length; offset += 128) {
      unsigned row = span.first_token + offset;
      coordinates[row] = {span.resident, span.position + offset, span.first_token, end};
      if (offset >= first_scored) {
        unsigned score = span.first_score + (offset - first_scored);
        selected[score] = {row, score};
      }
    }
  }
}
