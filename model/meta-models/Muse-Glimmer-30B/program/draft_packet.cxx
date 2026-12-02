// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/math.h>
#include "program/text/epoch.h"

namespace kernel = loom::kernel;
using text::epoch::Epoch;
using Word = unsigned;

static kernel::configuration span_grid(Word spans) { return {{spans, 1, 1}, {64, 1, 1}}; }

// Only spans requesting trained proposals receive an owner. The target's
// token array also contains prompts and token-reuse offers in the same epoch.
[[loom::kernel(span_grid)]]
void muse_dflash_packet(const Epoch* epoch, const Word* tokens, Word* owners, Word* anchors, Word* ids, Word* dense_rows, float* phases, Word* counts) {
  Word ordinal = kernel::workgroup::id.x, lane = kernel::workitem::id.x;
  Word width = epoch->draft_depth + 1;
  if (ordinal == 0 && lane == 0) {
    Word rows = epoch->draft_owners * width;
    Word scored = epoch->draft_owners * epoch->draft_depth;
    counts[0] = rows;
    counts[1] = rows <= 32 ? rows : (rows + 63) / 64 * 64;
    counts[2] = scored;
    counts[3] = scored <= 32 ? scored : (scored + 63) / 64 * 64;
  }
  const auto& span = epoch->span(ordinal);
  if (span.drafts()) {
    Word owner = span.draft_owner, first = owner * width;
    Word anchor = tokens[span.first_token];
    if (lane == 0) {
      owners[owner * 4] = span.resident;
      owners[owner * 4 + 1] = span.position;
      owners[owner * 4 + 2] = span.first_token;
      owners[owner * 4 + 3] = span.length;
      anchors[owner] = anchor;
    }
    if (lane < width) {
      ids[first + lane] = lane == 0 ? anchor : 201818;
      dense_rows[first + lane] = first + lane;
    }
    float frequency = loom::scalar::approximate::expf(-13.122363377404328f * (float(lane) / 64.f));
    for (Word i = 0; i < width; ++i) {
      float angle = float(span.position + i) * frequency;
      Word at = (first + i) * 128 + lane * 2;
      phases[at] = loom::scalar::approximate::cosf(angle);
      phases[at + 1] = loom::scalar::approximate::sinf(angle);
    }
  }
}

static kernel::configuration score_grid(Word depth, Word owners) { return {{depth, owners, 1}, {256, 1, 1}}; }

// The classifier and selector consume rows after the anchor. Their compact
// row order keeps each owner's candidate chain contiguous.
[[loom::kernel(score_grid)]]
void muse_dflash_score_rows(const float* normalized, float* compact) {
  Word relative = kernel::workgroup::id.x, owner = kernel::workgroup::id.y, depth = kernel::workgroup::count.x;
  Word dst = owner * depth + relative, src = dst + owner + 1;
  for (Word channel = kernel::workitem::id.x; channel < 6656; channel += 256)
    compact[dst * 6656 + channel] = normalized[src * 6656 + channel];
}

static kernel::configuration publish_grid(Word owners) { return {{owners, 1, 1}, {32, 1, 1}}; }

[[loom::kernel(publish_grid)]]
void muse_dflash_publish(const Epoch* epoch, const Word* owners, const Word* selected, Word* tokens) {
  Word owner = kernel::workgroup::id.x, lane = kernel::workitem::id.x;
  Word first = owners[owner * 4 + 2], length = owners[owner * 4 + 3];
  if (lane + 1 < length) tokens[first + lane + 1] = selected[owner * epoch->draft_depth + lane];
}
