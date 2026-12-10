// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_history.h"
#include "draft_block.h"
#include "epoch.h"
#include "vocabulary.h"

namespace kernel = loom::kernel;
using namespace inkling::draft;
using inkling::Epoch;
using inkling::Span;

// One endpoint retains the final eight recurrent rows. A target verification
// can accept any prefix of that block, including only its anchor.
LOOM_INLINE static Size anchor_word(Size endpoint, unsigned field, unsigned position) {
  return endpoint + field + (position % block_rows) * hidden_width;
}

[[loom::kernel(row_grid<1, 128>)]] void inkling_draft_put_markov(const unsigned* epoch, const inkling::Coordinate* coordinates, const Word64* origins, const BFloat* source, BFloat* arena, unsigned anchor_field) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    const auto& coordinate = coordinates[row];
    unsigned position = coordinate.position;
    if (coordinate.end - position > block_rows) continue;
    auto destination = sequence::resident::row(origins, coordinate.resident);
    Size endpoint = Size(sequence::resident::write_origin(destination)) / sizeof(BFloat);
    BFloat* output = arena + anchor_word(endpoint, anchor_field, position);
    for (unsigned c = lane; c < hidden_width; c += 128) output[c] = source[Size(row) * hidden_width + c];
  }
}

[[loom::kernel(row_grid<1, 128>)]] void inkling_draft_packet(const Epoch* epoch, const unsigned* tokens, const Word64* origins, const BFloat* arena, unsigned* requests, unsigned* block_epoch, unsigned* score_epoch, unsigned* lengths, unsigned* depths, unsigned* anchors, BFloat* recurrent, unsigned anchor_field) {
  unsigned lane = kernel::workitem::id.x;
  unsigned owners = epoch->draft_owners;
  if (!kernel::workgroup::id.x && !lane) {
    requests[0] = owners;
    requests[1] = epoch->draft_depth;
    requests[2] = epoch->sampling_spans;
    block_epoch[0] = owners * block_rows;
    score_epoch[0] = epoch->draft_rows;
  }
  for (unsigned i = kernel::workgroup::id.x; i < epoch->spans; i += unsigned(kernel::workgroup::count.x)) {
    const Span& span = epoch->span(i);
    if (!span.drafts()) continue;
    unsigned owner = span.draft_owner;
    if (!lane) {
      lengths[owner] = span.position;
      lengths[owners + owner] = span.resident;
      depths[owner] = span.length - 1;
      depths[owners + owner] = span.first_proposal;
      anchors[owner] = tokens[span.first_token];
    }
    Size endpoint = inkling::history::readable_endpoint(origins, span.resident, span.position);
    const BFloat* source = arena + anchor_word(endpoint, anchor_field, span.position - 1);
    for (unsigned c = lane; c < hidden_width; c += 128) recurrent[Size(owner) * hidden_width + c] = source[c];
  }
}

static kernel::configuration publication_grid(Index spans) {
  return {{spans > Index{0} ? 1u : 0u, 1, 1}, {1, 1, 1}};
}

// A shortened offer moves subsequent inputs towards the beginning of the
// same buffer. Visiting spans and overlapping token ranges in forward order
// preserves their sources and needs no second verification packet.
[[loom::kernel(publication_grid)]] void inkling_draft_scatter(Epoch* epoch, const Selection* selections, unsigned* tokens, const unsigned* depths) {
  unsigned rows = 0, scores = 0, end = 0;
  unsigned owners = 0, longest = 0, proposals = 0;
  for (unsigned i = 0; i < epoch->spans; ++i) {
    Span& span = epoch->span(i);
    unsigned source = span.first_token;
    if (span.drafts()) {
      unsigned owner = span.draft_owner;
      unsigned kept = depths[owner];
      tokens[rows] = tokens[source];
      for (unsigned j = 0; j < kept; ++j) tokens[rows + 1 + j] = selections[owner].tokens[j];
      span.length = kept + 1;
      owners += unsigned(kept != 0);
      if (kept > longest) longest = kept;
      proposals += kept;
    } else if (source != rows) {
      for (unsigned j = 0; j < span.length; ++j) tokens[rows + j] = tokens[source + j];
    }
    span.first_token = rows;
    span.first_score = scores;
    if (span.known > span.length) span.known = span.length;
    scores += span.scores();
    rows += span.length;
    unsigned span_end = span.position + span.length;
    if (span_end > end) end = span_end;
  }
  epoch->rows = rows;
  epoch->end = end;
  epoch->scores = scores;
  epoch->draft_owners = owners;
  epoch->draft_depth = longest;
  epoch->draft_rows = proposals;
}
