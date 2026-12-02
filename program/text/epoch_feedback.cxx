// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "program/text/epoch.h"
#include "motif/sequence/verification.h"

#include <loomcxx/target.h>

[[loom::config("text.epoch.output_capacity")]] extern const unsigned output_capacity;
namespace kernel = loom::kernel;

constexpr unsigned select_output = 1;

// One lane finalizes one span. The count is available to the command before
// dispatch, including when a long prompt contributes only one span.
static kernel::configuration feedback_grid(unsigned spans, unsigned compute_units) {
  unsigned lanes = loom::target::subgroup::size();
  unsigned groups = (spans + lanes - 1) / lanes;
  unsigned capacity = 8 * compute_units;
  return {{groups < capacity ? groups : capacity, 1, 1}, {lanes, 1, 1}};
}

// Each 18-word span in the epoch has independent token and prediction
// origins. One target prediction follows each verified input, while a prompt
// requesting its next token has just one prediction for its final position.
// The host consumes three counts followed by target-selected IDs.
[[loom::kernel(feedback_grid)]] void text_epoch_feedback(const text::epoch::Epoch* epoch, const unsigned* tokens, const unsigned* predictions, unsigned* feedback) {
  unsigned lanes = kernel::workgroup::size.x;
  unsigned first = unsigned(kernel::workgroup::id.x) * lanes + unsigned(kernel::workitem::id.x);
  unsigned stride = unsigned(kernel::workgroup::count.x) * lanes;
  unsigned span_count = epoch->spans;
  unsigned eos = epoch->eos;
  for (unsigned i = first; i < span_count; i += stride) {
    const text::epoch::Span& span = epoch->span(i);
    unsigned length = span.length;
    unsigned first_prediction = span.first_score;
    unsigned first_input = span.first_token;
    unsigned credit = span.credit;
    unsigned* result = feedback + i * (3 + output_capacity);
    unsigned consumed = length;
    unsigned emitted = 0;
    unsigned proposed = 0;
    if (credit) {
      unsigned limit = credit < length ? credit : length;
      // Credit limits the proposed count. Acceptance can stop earlier at
      // EOS or at the first disagreement.
      proposed = limit - 1;
      emitted = sequence::publish_verified_prefix(tokens + first_input, predictions + first_prediction, result + 3, limit, eos);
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
