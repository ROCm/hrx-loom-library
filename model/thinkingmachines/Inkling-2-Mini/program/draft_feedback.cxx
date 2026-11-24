// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "draft_block.h"
#include "epoch.h"

#include <loomcxx/target.h>

using namespace inkling::draft;
namespace kernel = loom::kernel;

constexpr unsigned select_output = 1;

// One lane finalizes one span. The count is available to the command before
// dispatch, including when a long prompt contributes only one span.
static kernel::configuration feedback_grid(unsigned spans, unsigned compute_units) {
  unsigned lanes = loom::target::subgroup::size();
  unsigned groups = (spans + lanes - 1) / lanes;
  return {{resident_groups(groups, compute_units), 1, 1}, {lanes, 1, 1}};
}

// Each 18-word span in the epoch has independent token and prediction
// origins. One target prediction follows each verified input, while a prompt
// requesting its next token has just one prediction for its final position.
// The host consumes three counts followed by up to eight target-selected IDs.
[[loom::kernel(feedback_grid)]] void inkling_draft_feedback(const inkling::Epoch* epoch, const unsigned* tokens, const unsigned* predictions, unsigned* feedback) {
  unsigned lanes = kernel::workgroup::size.x;
  unsigned first = unsigned(kernel::workgroup::id.x) * lanes + unsigned(kernel::workitem::id.x);
  unsigned stride = unsigned(kernel::workgroup::count.x) * lanes;
  unsigned span_count = epoch->spans;
  unsigned eos = epoch->eos;
  for (unsigned i = first; i < span_count; i += stride) {
    const inkling::Span& span = epoch->span(i);
    unsigned length = span.length;
    unsigned first_prediction = span.first_score;
    unsigned first_input = span.first_token;
    unsigned credit = span.credit;
    unsigned* result = feedback + i * (3 + block_rows);
    unsigned consumed = length;
    unsigned emitted = 0;
    unsigned proposed = 0;
    if (credit) {
      unsigned limit = credit < length ? credit : length;
      // The first input is the anchor. Every remaining candidate was offered
      // to the target, including the suffix after its first disagreement.
      proposed = limit - 1;
      for (unsigned j = 0; j < limit; ++j) {
        unsigned next = predictions[first_prediction + j];
        result[3 + j] = next;
        emitted = j + 1;
        if (next == eos || emitted == limit || next != tokens[first_input + emitted]) break;
      }
      consumed = emitted;
    } else if (span.flags & select_output) {
      result[3] = predictions[first_prediction];
      emitted = 1;
    }
    result[0] = consumed;
    result[1] = emitted;
    result[2] = proposed;
  }
}
