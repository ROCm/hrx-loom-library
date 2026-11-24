// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>

namespace inkling {

// The control program appends one of these records per input span. Seed
// halves stay separate because the packed record has four-byte alignment.
struct Span {
  // Number of input rows reserved for the target.
  unsigned length;
  // Absolute position of the span's first token.
  unsigned position;
  // First target prediction for this span.
  unsigned first_score;
  // Index in the resident session directory.
  unsigned resident;
  // First token in the packed input stream.
  unsigned first_token;
  // Number of known inputs in the span.
  unsigned known;
  // Bit zero requests a successor and bit one requests trained proposals.
  unsigned flags;
  // Maximum outputs that the request can accept this epoch.
  unsigned credit;
  // Reserved control word preceding the draft indices.
  unsigned reserved0;
  // Dense owner index among sessions with a trained proposal.
  unsigned draft_owner;
  // First row of this owner's packed vocabulary projection.
  unsigned first_proposal;
  // Reserved word before the six-word sampling policy.
  unsigned reserved1;
  // Temperature applied to the target and trained draft logits.
  float temperature;
  // Probability mass retained by nucleus sampling.
  float top_p;
  // Maximum number of sampled candidates. Zero admits all candidates.
  unsigned top_k;
  // Padding before the request seed in the control program's options.
  unsigned reserved2;
  // Low word of the request's sampling seed.
  unsigned seed_low;
  // High word of the request's sampling seed.
  unsigned seed_high;

  LOOM_INLINE bool drafts() const { return (flags & 2u) && length > 1; }
  LOOM_INLINE unsigned scores() const { return credit ? length : flags & 1u; }
};

struct Epoch {
  // Total number of packed input rows.
  unsigned rows;
  // Greatest exclusive position across all spans.
  unsigned end;
  // Number of span records following this header.
  unsigned spans;
  // Total target predictions.
  unsigned scores;
  // Number of sessions offering trained proposals.
  unsigned draft_owners;
  // Longest trained offer in this epoch.
  unsigned draft_depth;
  // Total rows reserved in the trained draft vocabulary projection.
  unsigned draft_rows;
  // Token ID that ends generation for this model.
  unsigned eos;
  // Number of spans to visit for sampling, or zero for an all-greedy epoch.
  unsigned sampling_spans;
  // Reserved final word before the span records.
  unsigned reserved;

  LOOM_INLINE const Span& span(unsigned i) const { return reinterpret_cast<const Span*>(this + 1)[i]; }
  LOOM_INLINE Span& span(unsigned i) { return reinterpret_cast<Span*>(this + 1)[i]; }
};

// Every live token has one coordinate, including prompt rows without a score.
struct Coordinate {
  // Resident session whose attention and convolution state this token uses.
  unsigned resident;
  // Absolute token position in that session.
  unsigned position;
  // Offset of the span's first token within the packed epoch.
  unsigned first_token;
  // Exclusive absolute position following the span.
  unsigned end;

  LOOM_INLINE unsigned start_position(unsigned row) const { return position - (row - first_token); }
};

static_assert(sizeof(Span) == 18 * sizeof(unsigned));
static_assert(sizeof(Epoch) == 10 * sizeof(unsigned));
static_assert(sizeof(Coordinate) == 4 * sizeof(unsigned));

}  // namespace inkling
