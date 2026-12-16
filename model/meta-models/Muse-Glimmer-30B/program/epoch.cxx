// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/math.h>
#include "motif/sequence/resident.h"
#include "program/text/epoch.h"

namespace kernel = loom::kernel;
using text::epoch::Epoch;
using Word = unsigned;
using Address = unsigned long long;

[[loom::symbol("ggml_scaled_f16_panel_extent"), loom::pure]] Word panel_extent(Word padded_rows, Word capacity);

// A span owns consecutive packed rows. Distribute its positions along X. A
// decode-only epoch uses one group per resident, and a single long prompt can
// use the whole device. No workgroup searches the other residents' records.
static kernel::configuration packet_grid(Word rows, Word spans, Word units) {
  Word divisor = spans ? spans : 1;
  Word per_span = (rows + divisor - 1) / divisor;
  Word budget = (8 * units + divisor - 1) / divisor;
  return {{per_span < budget ? per_span : budget, spans, 1}, {64, 1, 1}};
}

[[loom::kernel(packet_grid)]]
void muse_epoch_unpack(Word capacity, const Epoch* epoch, const Address* directory, Word* records, Word* destinations, float* phases, Word* selections, Word* rounded) {
  Word group = kernel::workgroup::id.x, owner = kernel::workgroup::id.y;
  Word stride = kernel::workgroup::count.x, lane = kernel::workitem::id.x;
  const auto& span = epoch->span(owner);
  if (group == 0 && owner == 0 && lane == 0) {
    Word padded = (epoch->rows + 63) / 64 * 64;
    // The target has several matrix tile sizes. The draft feature encoder
    // uses a fixed 64-row tile. Both pack from the same live token rows.
    rounded[0] = epoch->rows <= 32 ? epoch->rows : panel_extent(padded, capacity);
    rounded[2] = padded;
    rounded[1] = epoch->scores <= 32 ? epoch->scores : (epoch->scores + 63) / 64 * 64;
  }
  auto pages = sequence::resident::page_map(directory, span.resident);
  Word first_scored = span.length - span.scores();
  // Muse's local-attention heads rotate adjacent channel pairs with theta=500000.
  float frequency = loom::scalar::approximate::expf(-13.122363377404328f * (float(lane) / 64.f));
  for (Word local = group; local < span.length; local += stride) {
    Word token = span.first_token + local, position = span.position + local;
    if (lane == 0) {
      destinations[token] = pages[position / 16] * 16 + position % 16;
      records[4 * token] = span.resident;
      records[4 * token + 1] = position;
      records[4 * token + 2] = 1;
      records[4 * token + 3] = 0;
      if (local >= first_scored) {
        Word score = span.first_score + local - first_scored;
        selections[2 * score] = token;
        selections[2 * score + 1] = owner;
      }
    }
    float angle = float(position) * frequency;
    phases[128 * token + 2 * lane] = loom::scalar::approximate::cosf(angle);
    phases[128 * token + 2 * lane + 1] = loom::scalar::approximate::sinf(angle);
  }
  // The attention classifier reads the activity bit up to the storage capacity.
  Word first = epoch->rows + (owner * stride + group) * 64 + lane;
  for (Word token = first; token < capacity; token += epoch->spans * stride * 64) records[4 * token + 2] = 0;
}

static kernel::configuration score_grid(Word scores) { return {{scores, 1, 1}, {256, 1, 1}}; }

[[loom::kernel(score_grid)]]
void muse_gather_scores(const Word* selected, const float* normalized, float* scores) {
  Word score = kernel::workgroup::id.x, row = selected[2 * score];
  for (Word channel = kernel::workitem::id.x; channel < 6656; channel += 256)
    scores[6656 * score + channel] = normalized[6656 * row + channel];
}
