// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/template.h>
#include "draft_proposal.h"

namespace kernel = loom::kernel;
using Index = loom::type::index;
using Offset = loom::type::offset;
using Scores = loom::type::buffer<const unsigned char>;
using Word64 = unsigned long long;

using inkling::draft::vocabulary;
constexpr unsigned span_header_words = 10;
constexpr unsigned span_words = 18;
constexpr unsigned verify_width = 8;

LOOM_TEMPLATE_DECL("sampling.categorical_excluding")
unsigned sample_word(bool bf16, Index columns, Scores logits, Offset origin, unsigned excluded,
                     float temperature, float top_p, unsigned top_k, Word64 seed, Word64 position);

template <unsigned Rows>
static kernel::configuration sample_grid(unsigned spans, unsigned compute_units) {
  unsigned capacity = compute_units * (8 / Rows);
  return {{spans < capacity ? spans : capacity, Rows, 1}, {256, 1, 1}};
}

// The host copies six policy words after each span. Unpacking the seed by
// word also preserves its high half on targets with four-byte alignment.
struct Policy {
  // Scale of the logits before sampling.
  float temperature;
  // Probability mass retained by nucleus sampling.
  float top_p;
  // Maximum number of candidate tokens. Zero admits the full vocabulary.
  unsigned top_k;
  // Request seed shared by the target and trained draft.
  Word64 seed;

  LOOM_INLINE bool active() const { return temperature > 0.f && top_k != 1; }
};

LOOM_INLINE static Policy policy(const unsigned* span) {
  return {__builtin_bit_cast(float, span[12]), __builtin_bit_cast(float, span[13]), span[14],
          (Word64(span[17]) << 32) | span[16]};
}

template <bool BFloat>
LOOM_INLINE static void sample(Policy settings, Scores logits, unsigned score_row, unsigned* output, unsigned position) {
  Offset origin{Word64(score_row) * vocabulary * (BFloat ? 2 : 4)};
  unsigned id = sample_word(BFloat, Index{vocabulary}, logits, origin, ~0u, settings.temperature, settings.top_p, settings.top_k, settings.seed, position);
  if (!kernel::workitem::id.x) *output = id;
}

// A prompt selects its successor, while verification selects a successor
// after each input. The target head can supply a subrange of those rows.
[[loom::kernel(sample_grid<verify_width>)]]
void inkling_sample_target(const unsigned* epoch, Scores logits, unsigned* ids, unsigned first_score, unsigned score_count) {
  unsigned step = kernel::workgroup::count.x;
  unsigned spans = epoch[2];
  for (unsigned i = kernel::workgroup::id.x; i < spans; i += step) {
    const unsigned* span = epoch + span_header_words + i * span_words;
    Policy settings = policy(span);
    if (!settings.active()) continue;
    unsigned length = span[0];
    bool verifying = span[7] != 0;
    unsigned results = verifying ? length : (span[6] & 1u);
    for (unsigned j = kernel::workgroup::id.y; j < results; j += verify_width) {
      unsigned row = span[2] + j;
      unsigned relative = row - first_score;
      if (relative < score_count) {
        // Later rows can reuse a previous draw's workgroup scratch.
        if (i >= step || j >= verify_width) kernel::workgroup::barrier();
        sample<false>(settings, logits, relative, ids + row, span[1] + (verifying ? j + 1 : length));
      }
    }
  }
}

// Each owner reads one packed BF16 logit row for the current proposal. The
// absolute position couples its Philox draw to the target's verification.
[[loom::kernel(sample_grid<1>)]]
void inkling_draft_sample(const unsigned* epoch, Scores logits, inkling::draft::Selection* selections, unsigned proposal, const unsigned* depths) {
  unsigned step = kernel::workgroup::count.x;
  unsigned spans = epoch[2];
  for (unsigned i = kernel::workgroup::id.x; i < spans; i += step) {
    const unsigned* span = epoch + span_header_words + i * span_words;
    Policy settings = policy(span);
    if (!settings.active() || !(span[6] & 2u) || span[0] <= 1) continue;
    unsigned owner = span[9];
    if (proposal < depths[owner]) {
      if (i >= step) kernel::workgroup::barrier();
      sample<true>(settings, logits, span[10] + proposal, &selections[owner].tokens[proposal], span[1] + proposal + 1);
    }
  }
}
