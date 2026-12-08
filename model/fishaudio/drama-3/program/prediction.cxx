// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include <loomcxx/kernel.h>

namespace batch = fish::batch;

static inline void write_prediction_row(unsigned* work, unsigned row_index, unsigned slot, unsigned position) {
  unsigned* span = work + batch::spans_at() / 4 + row_index * 4;
  span[0] = slot;
  span[1] = position;
  span[2] = row_index;
  span[3] = 1;
  unsigned* row = work + batch::rows_at() / 4 + row_index * 4;
  row[0] = slot;
  row[1] = position;
  row[2] = 0;
  row[3] = 1;
  work[batch::members_at() / 4 + row_index] = slot;
}

// The next backbone can advance its private row descriptor once EOS and the
// first residual are known. Publishing this frame, including its other eight
// codes and RNG progress, still belongs to fish_advance_prediction at the join.
extern "C" [[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void fish_following_row(const unsigned* work, const unsigned* labels, unsigned* following) {
  unsigned next_step = work[batch::step_at / 4] + 1;
  bool live = work[0] && next_step < work[batch::limits_at / 4] && labels[0] != batch::end_token;
  following[0] = following[1] = unsigned(live);
  following[2] = work[2];
  following[3] = work[3];
  // A retiring voice still owns the preceding frame's matrix update. Keep
  // its slot addressable until the backbone has published that state.
  following[batch::original_rows_at / 4] = work[0];
  if (work[0]) {
    unsigned slot = work[batch::members_at() / 4];
    unsigned position = work[batch::rows_at() / 4 + 1] + 1;
    write_prediction_row(following, 0, slot, position);
    // The overlapping backbone reads this private packet before the next
    // host cohort. Its row still belongs to the same resident cache.
    auto* incoming = reinterpret_cast<const batch::Cache*>(work + batch::cache_at() / sizeof(unsigned));
    auto* successor = reinterpret_cast<batch::Cache*>(following + batch::cache_at() / sizeof(unsigned));
    successor[slot] = incoming[slot];
  }
}

// One work item compacts this submission’s rows. Stable compaction only writes at or
// before the row being read. The predictor continues to address resident KV,
// recurrent state, and RNG by slot; feedback preserves the original ordinals.
extern "C" [[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void fish_advance_prediction(unsigned* work, const unsigned* labels, unsigned char* output, unsigned short* stream, unsigned origin, unsigned stride) {
  unsigned step = work[batch::step_at / 4];
  unsigned original = work[batch::original_rows_at / 4];
  unsigned input = 0, survivors = 0;
  bool continuing = step + 1 < work[batch::steps_at / 4];
  for (unsigned ordinal = 0; ordinal < original; ++ordinal) {
    unsigned& accepted = work[batch::accepted_counts_at() / 4 + ordinal];
    unsigned limit = work[batch::limits_at / 4 + ordinal];
    bool was_live = step < limit && accepted == step;
    const unsigned* label = labels + input * batch::words_per_label;
    bool live = was_live && label[0] != batch::end_token;
    unsigned slot = 0;
    if (live) {
      slot = work[batch::members_at() / 4 + input];
      unsigned frame = work[batch::seeds_at() / 4 + slot * 4 + 2];
      auto target = origin + batch::code_index(slot, frame, stride);
      for (unsigned book = 0; book < batch::books; ++book) {
        unsigned short code = static_cast<unsigned short>(label[book + 1]);
        stream[target + book] = code;
      }
      ++accepted;
    }
    if (live && continuing && step + 1 < limit) {
      unsigned* old_row = work + batch::rows_at() / 4 + input * 4;
      unsigned position = old_row[1] + 1;
      write_prediction_row(work, survivors, slot, position);
      // A performance has at most 1,024 acoustic frames. Its 64-bit sampling
      // counter uses these low bits; the high word remains zero.
      ++work[batch::seeds_at() / 4 + slot * 4 + 2];
      ++survivors;
    }
    if (was_live) ++input;
  }
  work[batch::step_at / 4] = step + 1;
  if (continuing) {
    work[0] = survivors;
    work[1] = survivors;
    return;
  }

  // Every prediction has consumed its labels. The waveform can now reuse
  // their output storage and the live-row spans under the original ordinals.
  const auto& delivery = *reinterpret_cast<const batch::Delivery*>(work + batch::delivery_at() / 4);
  unsigned audible = 0;
  for (unsigned ordinal = 0; ordinal < original; ++ordinal) {
    unsigned slot = work[batch::dac_members_at() / 4 + ordinal * 2];
    unsigned first = work[batch::dac_members_at() / 4 + ordinal * 2 + 1];
    unsigned accepted = work[batch::accepted_counts_at() / 4 + ordinal];
    unsigned* span = work + batch::spans_at() / 4 + ordinal * 4;
    span[0] = slot;
    span[1] = first;
    span[2] = ordinal;
    span[3] = accepted;
    audible |= accepted;
    unsigned samples = accepted * batch::samples_per_frame;
    if (delivery.playback) {
      auto& row = reinterpret_cast<audio::playback::Row*>(work + batch::prediction_bytes() / 4)[ordinal];
      if (accepted < delivery.width) {
        audio::playback::Size start = audio::playback::Size(first) * batch::samples_per_frame;
        row.live = samples;
        row.count = unsigned(audio::playback::ready<fish::state::playback_hop>(start + samples, row.rate) -
                             audio::playback::ready<fish::state::playback_hop>(start, row.rate));
      }
      samples = row.count;
    }
    unsigned char* packet = output + delivery.origin + ordinal * delivery.record_bytes;
    auto* header = reinterpret_cast<unsigned*>(packet);
    header[0] = accepted;
    header[1] = samples;
    if (work[batch::capture_at() / sizeof(unsigned) + ordinal / 32] & (1u << (ordinal % 32))) {
      auto* take = reinterpret_cast<unsigned short*>(packet + batch::result_header);
      for (unsigned frame = 0; frame < accepted; ++frame) {
        auto at = origin + batch::code_index(slot, first + frame, stride);
        for (unsigned book = 0; book < batch::books; ++book) take[frame * batch::books + book] = stream[at + book];
      }
    }
  }
  // All-EOS batches need no waveform dispatches. Mixed batches keep their
  // output ordinals, including the empty response for a finished request.
  work[0] = audible ? original : 0;
  work[1] = original;
}
