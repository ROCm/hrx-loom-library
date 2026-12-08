// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "program/audio/playback_plan.h"
#include "program/speech/batch.h"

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
constexpr unsigned generation = 6;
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

// The CPU retains phase, membership count, transfer range, and each row's
// offset and published count. The device needs only the detailed descriptors.
Bytes pocket_plan_audio(Bytes payload, unsigned rows_at, Size state_stride, unsigned native_stride, unsigned count, speech::Batch batch) {
  auto offers = batch.offers;
  auto plan = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_, 8>(t::offset{16u + count * 8}));
  unsigned start = count * native_stride, cursor = start;
  write<unsigned>(plan, 0, generation);
  write<unsigned>(plan, 4, count);
  write<unsigned>(plan, 8, start);
  for (unsigned i = 0; i < count; ++i) {
    auto member = batch[i];
    Size slot = member.resident_row;
    unsigned offer = unsigned(member.work_offset);
    Size history = (slot + 1) * state_stride - p::history_bytes<hop>;
    unsigned at = rows_at + i * sizeof(p::Row);
    write<unsigned>(plan, 16 + i * 8, cursor - start);
    cursor += p::plan256(payload, at, history, i * native_stride + score_bytes, block,
                         read<unsigned>(offers, offer + 40), cursor, read<Size>(offers, offer + 32),
                         p::unity + read<unsigned>(offers, offer + 20), read<unsigned>(offers, offer + 44) != 0, score_bytes);
    write<unsigned>(plan, 20 + i * 8, read<unsigned>(payload, at + __builtin_offsetof(p::Row, count)));
  }
  write<unsigned>(plan, 12, cursor - start);
  return plan;
}
