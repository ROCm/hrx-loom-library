// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "program/audio/playback_plan.h"
#include "program/speech/batch.h"
#include "program/speech/execution.h"

namespace p = audio::playback;
namespace t = loom::type;
using p::Bytes;
using p::Read;
using p::Size;
using p::read;
using p::write;

namespace {
constexpr unsigned hop = 256, block = 1920;
constexpr unsigned score_bytes = sizeof(float);
constexpr unsigned rate_at = 48;
constexpr unsigned voice_encoding = 2;
constexpr unsigned generation = 6;
constexpr unsigned playback_stage = 8;
constexpr unsigned native_plan_bytes = 2 * sizeof(unsigned);
constexpr unsigned playback_rows_at = native_plan_bytes + sizeof(unsigned);

bool has_playback(Read plan) {
  return static_cast<Size>(loom::buffer::length(plan)) != native_plan_bytes;
}
}

// Text/audio packets start on the next eight-byte boundary after the rate.
[[loom::inline]] t::offset pocket_request_header() { return t::offset{56}; }
[[loom::inline]] t::offset pocket_playback_history() { return t::offset{p::history_bytes<hop>}; }
[[loom::inline]] Size pocket_playback_capacity() { return p::max_count<hop>(block); }
struct NativeBlock {
  // Samples produced by a decoder step before its EOS decision.
  Size samples;
  // Size of the EOS score at the front of the row, in bytes.
  Size prefix;
};

[[loom::inline]] NativeBlock pocket_native_block() { return {block, score_bytes}; }

// A native plan holds the stage and feedback length. A playback plan adds
// the feedback origin and a pair of words per row for individual publication.
Bytes pocket_native_plan(unsigned phase, unsigned count, unsigned native_stride) {
  auto plan = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_, 4>(t::offset{native_plan_bytes}));
  // At the model's maximum 65,536 rows, even native PCM fits in a u32 byte count.
  unsigned row_bytes = phase == voice_encoding ? 32 * sizeof(float) : 0u;
  if (phase == generation) row_bytes = native_stride;
  write<unsigned>(plan, 0, phase);
  write<unsigned>(plan, 4, count * row_bytes);
  return plan;
}

LOOM_TEMPLATE_DEF(speech::forward)
void pocket_forward(Read plan, speech::Execution execution) {
  execution.dispatch(read<unsigned>(plan, 0));
  unsigned length = read<unsigned>(plan, 4);
  if (has_playback(plan)) {
    execution.dispatch(playback_stage);
    execution.feedback(read<unsigned>(plan, native_plan_bytes), length);
  } else if (length) {
    execution.feedback(0, length);
  }
}

struct FeedbackRow {
  // Byte origin of this row in the completed feedback, after the device read.
  Size offset;
  // Frames emitted by the optional playback stage.
  Size playback_frames;
  // The row contains pitch-preserving playback output and its status word.
  bool playback;
};

FeedbackRow pocket_feedback_row(Read plan, Size ordinal, Size native_stride) {
  if (!has_playback(plan)) return {ordinal * native_stride, 0, false};
  unsigned at = playback_rows_at + unsigned(ordinal) * 2 * sizeof(unsigned);
  return {read<unsigned>(plan, at), read<unsigned>(plan, at + sizeof(unsigned)), true};
}

void pocket_set_speed(Bytes state, float speed) { write<unsigned>(state, rate_at, p::rate(speed) - p::unity); }
Size pocket_heard(Read state) {
  return p::ready<hop>(read<Size>(state, 32), p::unity + read<unsigned>(state, rate_at));
}

// The decoder predicts EOS several blocks before the terminal sentinel.
// That sentinel publishes its score and drops its native waveform. Only the
// last text chunk drains the playback history shared by all chunks.
void pocket_offer_audio(Bytes offer, Read state, unsigned tail) {
  unsigned step = read<unsigned>(state, 24);
  int eos = read<int>(state, 28);
  bool sentinel = eos >= 0 && step >= unsigned(eos) + tail;
  bool last = read<unsigned>(state, 20) + 1 == read<unsigned>(state, 16);
  write<unsigned>(offer, 20, read<unsigned>(state, rate_at));
  write<Size>(offer, 32, read<Size>(state, 32));
  write<unsigned>(offer, 40, sentinel ? 0u : block);
  write<unsigned>(offer, 44, unsigned(sentinel && last));
}

t::offset pocket_playback_bytes(unsigned phase, unsigned count, speech::Batch batch) {
  auto offers = batch.offers;
  if (phase == generation) {
    for (unsigned i = 0; i < count; ++i) {
      unsigned at = unsigned(batch[i].work_offset);
      if (read<unsigned>(offers, at + 20)) return t::offset{count * unsigned(sizeof(p::Row))};
    }
  }
  return t::offset{0};
}

// The device reads playback descriptors; the retained host plan only needs
// the row offsets and frame counts to publish the completed feedback.
Bytes pocket_plan_audio(Bytes payload, unsigned rows_at, Size state_stride, unsigned native_stride, unsigned count, speech::Batch batch) {
  auto offers = batch.offers;
  auto plan = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_, 8>(t::offset{playback_rows_at + count * 2 * sizeof(unsigned)}));
  unsigned start = count * native_stride, cursor = start;
  write<unsigned>(plan, 0, generation);
  write<unsigned>(plan, native_plan_bytes, start);
  for (unsigned i = 0; i < count; ++i) {
    auto member = batch[i];
    Size slot = member.resident_row;
    unsigned offer = unsigned(member.work_offset);
    Size history = (slot + 1) * state_stride - p::history_bytes<hop>;
    unsigned at = rows_at + i * sizeof(p::Row);
    unsigned plan_row = playback_rows_at + i * 2 * sizeof(unsigned);
    write<unsigned>(plan, plan_row, cursor - start);
    cursor += p::plan256(payload, at, history, i * native_stride + score_bytes, block,
                         read<unsigned>(offers, offer + 40), cursor, read<Size>(offers, offer + 32),
                         p::unity + read<unsigned>(offers, offer + 20), read<unsigned>(offers, offer + 44) != 0, score_bytes);
    write<unsigned>(plan, plan_row + sizeof(unsigned), read<unsigned>(payload, at + __builtin_offsetof(p::Row, count)));
  }
  write<unsigned>(plan, 4, cursor - start);
  return plan;
}
