// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include "program/audio/playback_plan.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

// The scheduler may move any request between packed rows. Offers carry actual
// prompt rows or acoustic codes, while the persistent position is per slot.
// Publishing a waveform and sampling the next code advance different cursors.
namespace b = loom::buffer;
namespace t = loom::type;
using Bytes = t::buffer<unsigned char>;
using Read = t::buffer<const unsigned char>;
using Size = unsigned long long;

[[loom::import("input", "require")]] void fish_require(unsigned accepted, Read message);
int fish_prompt_tokens(Read piece, Bytes target, int start, int limit);
int fish_valid_line(Read line);
Size fish_open_record(Read records, Size origin, Size length);
Bytes fish_seal(Read text, Read acoustic);

namespace {
constexpr unsigned context = fish::state::context;
enum RequestKind : unsigned { synthesis, encoding_voice = 2, preparing_prefix, saving_prefix, restoring_prefix, ready_voice, draining_playback };
constexpr unsigned transfer_stage = 5;
constexpr unsigned playback_stage = 6;
constexpr unsigned rate_at = 40;
constexpr unsigned hop = fish::state::playback_hop;
constexpr unsigned samples_per_frame = 2048;
namespace play = audio::playback;
constexpr unsigned playback_rows = fish::batch::rows_at;
constexpr unsigned voice_offset_at = 56;
constexpr unsigned prefix_rows_at = 44;
constexpr unsigned label_count_at = 48;
constexpr unsigned capacity = fish::batch::slots;
constexpr unsigned max_rows = fish::batch::prompt_rows;
constexpr unsigned row_bytes = fish::batch::label_bytes;
constexpr unsigned header = 64;
constexpr unsigned capture_at = header + context * row_bytes;
constexpr unsigned audio_limit = 1024;
constexpr unsigned quantum = fish::batch::frames_per_chunk;
constexpr unsigned frame_bytes = fish::batch::code_bytes;
constexpr unsigned accepted_at = capture_at + quantum * frame_bytes;
constexpr unsigned text_at = accepted_at + audio_limit * frame_bytes;

constexpr unsigned semantic = 248099;

template <class B>
Read ro(B buffer) {
  return b::cast<const unsigned char>(buffer);
}
template <unsigned Limit>
[[loom::inline]] unsigned bounded(unsigned n) {
  loom::assume(loom::predicate::range(n, 0u, Limit - 1));
  return n;
}
[[loom::inline]] t::offset extent(Size n) {
  loom::assume(loom::predicate::range(n, 0ULL, 0x7fffffffffffffffULL));
  return t::offset{n};
}
Bytes make(Size bytes) { return b::root(b::alloca<loom::memory_space::private_, 8>(extent(bytes))); }
Size size(Read x) { return static_cast<Size>(b::length(x)); }
#define literal(text) b::root(b::constant(text))
template <class T, class B>
T load(B src, Size at) {
  return b::view<1>(b::cast<const T>(src), extent(at), {})[0];
}
template <class T>
void store(Bytes dst, Size at, T val) {
  b::view<1>(b::cast<T>(dst), extent(at), {})[0] = val;
}
template <class B>
void copy(B src, Size off, Bytes dst, Size dest, Size count) {
  b::copy(src, extent(off), dst, extent(dest), extent(count));
}
Bytes slice(Read x, Size pos, Size count) {
  auto y = make(count);
  copy(x, pos, y, 0, count);
  return y;
}
Read join(Read x, Read y) {
  auto a = size(x), z = size(y);
  auto out = make(a + z);
  copy(x, 0, out, 0, a);
  copy(y, 0, out, a, z);
  return ro(out);
}
void check(bool ok, Read diagnostic) { fish_require(ok ? 1u : 0u, diagnostic); }
bool starts(Read text, Size at, Read prefix) {
  return at <= size(text) && size(prefix) <= size(text) - at &&
         b::compare::bytes(text, extent(at), prefix, extent(0), extent(size(prefix))) == 0;
}
unsigned whitespace(Read text, unsigned at) {
  // A directed line has already passed UTF-8 validation. Match the same Unicode
  // White_Space scalars used by the tokenizer and Drama's speaker convention.
  unsigned c = load<unsigned char>(text, at);
  if (c == 32 || (c >= 9 && c <= 13)) return 1;
  if (c < 0xc0) return 0;
  if (c == 0xc2) {
    unsigned d = load<unsigned char>(text, at + 1);
    return d == 0x85 || d == 0xa0 ? 2 : 0;
  }
  if (c == 0xe1 || c == 0xe2 || c == 0xe3) {
    unsigned d = load<unsigned char>(text, at + 1), e = load<unsigned char>(text, at + 2);
    if ((c == 0xe1 && d == 0x9a && e == 0x80) ||
        (c == 0xe2 && d == 0x80 && ((e >= 0x80 && e <= 0x8a) || e == 0xa8 || e == 0xa9 || e == 0xaf)) ||
        (c == 0xe2 && d == 0x81 && e == 0x9f) || (c == 0xe3 && d == 0x80 && e == 0x80))
      return 3;
  }
  return 0;
}
Read tagged(Read text, unsigned speaker, bool reference) {
  unsigned initial = 0;
  while (initial < size(text)) {
    unsigned w = whitespace(text, initial);
    if (!w) break;
    initial += w;
  }
  if (starts(text, initial, literal("<|speaker:"))) {
    if (!reference || !initial) return text;
    unsigned end = initial + 10;
    while (load<unsigned char>(text, end) != '>') ++end;
    ++end;
    return join(ro(slice(text, initial, end - initial)),
                join(ro(slice(text, 0, initial)), ro(slice(text, end, size(text) - end))));
  }
  Bytes tag = make(speaker < 10 ? 14 : 15);
  copy(literal("<|speaker:"), 0, tag, 0, 10);
  unsigned at = 10;
  if (speaker >= 10) {
    store<unsigned char>(tag, at, '1');
    ++at;
  }
  store<unsigned char>(tag, at, '0' + speaker % 10);
  copy(literal("|> "), 0, tag, at + 1, 3);
  return join(ro(tag), text);
}
int append(Bytes state, int row, Read text) {
  int end = fish_prompt_tokens(text, state, row, context - 1);
  check(end < int(context), literal("Fish prompt leaves no room for the next acoustic frame"));
  return end;
}
Read reference_text(Read line, unsigned speaker) {
  unsigned number = speaker + 1;
  auto digits = make(number < 10 ? 1 : 2);
  if (number >= 10) store<unsigned char>(digits, 0, '1');
  store<unsigned char>(digits, number < 10 ? 0 : 1, '0' + number % 10);
  auto ref = join(join(literal("\n\n[Reference "), ro(digits)), literal("]\nText: "));
  return join(join(ref, tagged(line, speaker, true)), literal("\nSpeech: "));
}
Read introduction(bool references) {
  return references ? literal("convert the provided text to speech reference to the following:")
                    : literal("convert the provided text to speech");
}
void acoustic_rows(Read source, Size origin, Bytes state, unsigned row, unsigned frames) {
  for (unsigned j = 0; j < frames; ++j) {
    unsigned target = header + (row + j) * row_bytes;
    for (unsigned book = 0; book < 10; ++book) {
      unsigned code = load<unsigned short>(source, origin + j * frame_bytes + book * 2);
      store<unsigned>(state, target + 4 + book * 4, code);
      if (!book) store<unsigned>(state, target, semantic + code);
    }
  }
}
int user(Bytes state, int row, Read text) {
  row = append(state, row, literal("<|im_start|>user\n"));
  row = append(state, row, tagged(text, 0, false));
  row = append(state, row, literal("<|im_end|>\n"));
  return append(state, row, literal("<|im_start|>assistant\n<|voice|>"));
}
int records(Bytes dst, int row, Read packed, bool is_reference, unsigned which) {
  Size pos = 0;
  while (pos < size(packed)) {
    check(size(packed) - pos >= 8, literal("incomplete Fish take length"));
    Size len = load<Size>(packed, pos);
    pos += 8;
    check(len <= size(packed) - pos, literal("truncated Fish take"));
    Size txt = fish_open_record(packed, pos, len);
    Read line = ro(slice(packed, txt, pos + len - txt));
    if (is_reference) {
      check(which < 16, literal("Drama accepts at most sixteen ordered voice references"));
      row = append(dst, row, reference_text(line, which));
    } else
      row = user(dst, row, line);
    unsigned frames = unsigned((txt - pos - 16) / 20);
    check(frames <= context - 1 - unsigned(row), literal("Fish prompt exceeds acoustic context capacity"));
    acoustic_rows(packed, pos + 16, dst, unsigned(row), frames);
    row += int(frames);
    ++which;
    pos += len;
    if (!is_reference) row = append(dst, row, literal("<|im_end|>\n"));
  }
  return row;
}
// A voice whose transcript fills the context can still be exported as a take.
// Its resident state contains just the portable codes and text in that case.
unsigned voice_codes_at(Read state) {
  unsigned labels = load<unsigned>(state, label_count_at);
  return header + (labels < context ? labels * row_bytes : 0);
}
}  // namespace

Bytes fish_open_voice(Read transcript, Size samples) {
  check(size(transcript) && size(transcript) <= 65536 && fish_valid_line(transcript),
        literal("Fish voice preparation requires the directed transcript of the recording"));
  check(samples && samples <= Size(audio_limit) * 2048,
        literal("Fish references must contain 1 through 2097152 samples at 44100 Hz"));
  unsigned frames = unsigned((samples + 2047) / 2048);
  int limit = int(context - 1 - frames);
  auto text_labels = make(header + unsigned(limit) * row_bytes);
  int row = fish_prompt_tokens(literal("<|im_start|>system\n"), text_labels, 0, limit);
  if (row <= limit) row = fish_prompt_tokens(introduction(true), text_labels, row, limit);
  if (row <= limit) row = fish_prompt_tokens(reference_text(transcript, 0), text_labels, row, limit);
  unsigned labels = row <= limit ? unsigned(row) + frames : context;
  unsigned codes_at = header + (labels < context ? labels * row_bytes : 0);
  auto state = make(codes_at + frames * frame_bytes + size(transcript));
  unsigned prefix = 0;
  if (labels < context) {
    copy(text_labels, header, state, header, unsigned(row) * row_bytes);
    // The acoustic tower consumes the successor label too. Leave the bridge
    // to the next speaker reference or text input, then split on a complete query tile so that
    // restoring preserves attention's floating-point reduction order.
    prefix = labels - 1 < max_rows ? labels - 1 : max_rows;
    prefix -= prefix % fish::batch::query_tile_rows;
  }
  store<unsigned>(state, 0, frames);
  store<unsigned>(state, 4, 0);
  store<unsigned>(state, 8, 0);
  store<unsigned>(state, 12, encoding_voice);
  store<unsigned>(state, 16, unsigned(samples));
  store<unsigned>(state, 20, unsigned(size(transcript)));
  store<unsigned>(state, 32, 0);
  store<unsigned>(state, 36, 0);
  store<unsigned>(state, prefix_rows_at, prefix);
  store<unsigned>(state, rate_at, 0);
  store<unsigned>(state, label_count_at, labels);
  copy(transcript, 0, state, codes_at + frames * frame_bytes, size(transcript));
  return state;
}
Size fish_checkpoint_bytes(Read state) {
  return fish::state::voice_bytes(load<unsigned>(state, prefix_rows_at));
}

Bytes fish_bind_voice(Bytes state, Read voice, Size offset, unsigned access) {
  constexpr unsigned save = 1, restore = 2;
  store<Size>(state, voice_offset_at, offset);
  if (access != restore) {
    unsigned prefix = load<unsigned>(voice, prefix_rows_at);
    copy(voice, header, state, header, prefix * row_bytes);
    store<unsigned>(state, 4, 0);
    store<unsigned>(state, 12, access == save ? preparing_prefix : synthesis);
  }
  return state;
}

Bytes fish_reference(Read state) {
  unsigned bytes = load<unsigned>(state, 0) * frame_bytes;
  unsigned at = voice_codes_at(state);
  return fish_seal(ro(slice(state, at + bytes, load<unsigned>(state, 20))), ro(slice(state, at, bytes)));
}

Bytes fish_open_request(Read text, Read voice, Read direction, Size seed, float speed, Read references, Read history,
                        unsigned capture) {
  check(speed >= 0.25f && speed <= 4.f, literal("playback speed must be between 0.25 and 4"));
  check(fish_valid_line(text), literal("invalid directed Fish line or reserved prompt token"));
  if (size(direction)) {
    check(fish_valid_line(direction), literal("invalid Fish stage direction"));
    auto cue = join(join(literal("["), direction), literal("] "));
    unsigned begin = 0;
    while (begin < size(text)) {
      unsigned step = whitespace(text, begin);
      if (!step) break;
      begin += step;
    }
    if (starts(text, begin, literal("<|speaker:"))) {
      unsigned end = begin + 10;
      while (load<unsigned char>(text, end) != '>') ++end;
      ++end;
      unsigned body = end;
      if (body < size(text)) body += whitespace(text, body);
      text =
          join(join(ro(slice(text, 0, end)), literal(" ")), join(cue, ro(slice(text, body, size(text) - body))));
    } else {
      text = join(cue, text);
    }
  }
  check(size(text) <= 65536, literal("directed Fish line exceeds 65536 bytes"));
  auto state = make(capture ? text_at + size(text) : accepted_at);
  if (capture) copy(text, 0, state, text_at, size(text));
  store<unsigned>(state, 32, 0);
  store<unsigned>(state, 36, 0);
  store<unsigned>(state, rate_at, play::rate(speed) - play::unity);
  store<Size>(state, 16, seed);
  store<unsigned>(state, 24, capture);
  store<unsigned>(state, 28, unsigned(size(text)));
  store<unsigned>(state, 8, 0);
  unsigned prefix = 0;
  int row;
  if (size(voice)) {
    unsigned labels = load<unsigned>(voice, label_count_at);
    check(labels < context, literal("Fish voice transcript and codes exceed the acoustic context capacity"));
    prefix = load<unsigned>(voice, prefix_rows_at);
    store<unsigned>(state, prefix_rows_at, prefix);
    unsigned tail_at = header + prefix * row_bytes;
    copy(voice, tail_at, state, tail_at, (labels - prefix) * row_bytes);
    row = records(state, int(labels), references, true, 1);
  } else {
    row = append(state, 0, literal("<|im_start|>system\n"));
    row = append(state, row, introduction(size(references) != 0));
    row = records(state, row, references, true, 0);
  }
  store<unsigned>(state, 4, prefix);
  store<unsigned>(state, 12, prefix ? restoring_prefix : synthesis);
  row = append(state, row, literal("<|im_end|>\n"));
  row = records(state, row, history, false, 0);
  row = user(state, row, text);
  store<unsigned>(state, 0, unsigned(row));
  return state;
}

// An offer contains progress and actual token rows only. A generation offer
// consists of the last prompt row or the last emitted frame.
Bytes fish_offer(Read state) {
  unsigned end = load<unsigned>(state, 0), at = load<unsigned>(state, 4), frame = load<unsigned>(state, 8);
  unsigned kind = load<unsigned>(state, 12);
  if (kind == encoding_voice) {
    auto offer = make(24);
    store<unsigned>(offer, 0, 2);
    store<unsigned>(offer, 4, 1);
    store<unsigned>(offer, 8, at);
    store<unsigned>(offer, 12, load<unsigned>(state, 16));
    store<unsigned>(offer, 16, end - at < 16 ? end - at : 16);
    return offer;
  }
  if (kind == saving_prefix || kind == restoring_prefix) {
    auto offer = make(24);
    store<unsigned>(offer, 0, transfer_stage);
    store<unsigned>(offer, 4, 1);
    store<Size>(offer, 8, load<Size>(state, voice_offset_at));
    store<unsigned>(offer, 16, load<unsigned>(state, prefix_rows_at));
    store<unsigned>(offer, 20, unsigned(kind == saving_prefix));
    return offer;
  }
  if (kind == preparing_prefix) end = load<unsigned>(state, prefix_rows_at) + 1;
  // Send one frame promptly. Thereafter four code frames share one waveform
  // dispatch. A shorter final quantum publishes only its original samples.
  unsigned published = load<unsigned>(state, 32);
  unsigned pending = frame - published;
  bool terminal = load<unsigned>(state, 36) != 0;
  if (kind == draining_playback || (pending && (!published || pending == quantum || terminal))) {
    unsigned width = published ? quantum : 1;
    auto offer = make(24 + pending * frame_bytes);
    store<unsigned>(offer, 0, kind == draining_playback ? playback_stage : width == 1 ? 3 : 4);
    store<unsigned>(offer, 16, load<unsigned>(state, rate_at));
    store<unsigned>(offer, 4, 1);
    store<unsigned>(offer, 8, published);
    store<unsigned>(offer, 12, pending);
    if (pending) copy(state, capture_at, offer, 24, pending * frame_bytes);
    return offer;
  }
  bool prefill = at + 1 < end;
  unsigned remaining = prefill ? end - at - 1 : 0;
  unsigned count = prefill ? (remaining < max_rows ? remaining : max_rows) : 1;
  auto offer = make(24 + (prefill ? count + 1 : 1) * row_bytes);
  store<unsigned>(offer, 0, prefill ? 0 : 1);
  store<unsigned>(offer, 4, count);
  store<unsigned>(offer, 8, prefill ? at : end - 1 + frame);
  store<unsigned>(offer, 12, frame);
  store<Size>(offer, 16, load<Size>(state, 16));
  copy(state, header + (prefill ? at : end - 1) * row_bytes, offer, 24, (prefill ? count + 1 : 1) * row_bytes);
  return offer;
}
Bytes fish_cohort(Read ranges, Read offers) {
  unsigned sequences = bounded<capacity + 1>(unsigned(size(ranges) / 24)), row = 0;
  // All offers selected by the service have the same stage tag.
  unsigned phase = load<unsigned>(offers, load<Size>(ranges, 8));
  unsigned rows = phase == 0 ? max_rows : capacity;
  unsigned tiles = 0;
  unsigned steps = 0;
  bool onset = false;
  bool wave = phase == 3 || phase == 4 || phase == playback_stage;
  bool playback = false;
  if (wave) {
    for (unsigned s = 0; s < sequences; ++s)
      playback |= load<unsigned>(offers, load<Size>(ranges, s * 24 + 8) + 16) != 0;
  }
  unsigned native_samples = phase == 3 ? samples_per_frame : phase == 4 ? quantum * samples_per_frame : 0;
  unsigned native_stride = 2 * (native_samples + native_samples / 64);
  unsigned start = sequences * native_stride;
  unsigned cursor = start;
  auto work = make(phase == 0 ? fish::batch::prompt_bytes :
                   phase == 1 ? fish::batch::prediction_bytes : playback_rows + (playback ? sequences * sizeof(play::Row) : 0));
  store<unsigned>(work, 8, phase);
  for (unsigned s = 0; s < sequences; ++s) {
    unsigned slot = bounded<capacity>(unsigned(load<Size>(ranges, s * 24)));
    Size off = load<Size>(ranges, s * 24 + 8);
    unsigned count = bounded<max_rows + 1>(load<unsigned>(offers, off + 4));
    unsigned span = fish::batch::spans_at + bounded<capacity>(s) * 16;
    if (phase == transfer_stage) {
      using Transfer = fish::batch::VoiceTransfer;
      store<Size>(work, span + __builtin_offsetof(Transfer, voice_offset), load<Size>(offers, off + 8));
      store<unsigned short>(work, span + __builtin_offsetof(Transfer, stream_row), slot);
      store<unsigned short>(work, span + __builtin_offsetof(Transfer, save), load<unsigned>(offers, off + 20));
      store<unsigned>(work, span + __builtin_offsetof(Transfer, prefix_rows), load<unsigned>(offers, off + 16));
      ++row;
      continue;
    }
    unsigned absolute = load<unsigned>(offers, off + 8), frame = load<unsigned>(offers, off + 12);
    store<unsigned>(work, span, slot);
    store<unsigned>(work, span + 4, absolute);
    if (playback) {
      Size history = Size(slot) * fish::state::stream_bytes + fish::state::playback_at;
      unsigned rate = load<unsigned>(offers, off + 16) + play::unity;
      cursor += play::plan512(work, playback_rows + s * sizeof(play::Row), history, s * native_stride, native_samples,
                                frame * samples_per_frame, cursor, Size(absolute) * samples_per_frame, rate, phase == playback_stage);
    }
    if (phase == playback_stage) {
      store<unsigned>(work, span + 12, 0);
      ++row;
      continue;
    }
    if (phase == 3 || phase == 4) {
      unsigned width = phase == 3 ? 1 : quantum;
      // Causal decoding makes padded final frames invisible to the client.
      unsigned target = fish::batch::queued_codes + s * width * frame_bytes;
      copy(offers, off + 24, work, target, frame * frame_bytes);
      for (unsigned j = frame; j < width; ++j)
        copy(offers, off + 24 + (frame - 1) * frame_bytes, work, target + j * frame_bytes, frame_bytes);
      store<unsigned>(work, span + 12, frame);
      store<unsigned>(work, fish::batch::dac_members_at + s * 8, slot);
      store<unsigned>(work, fish::batch::dac_members_at + s * 8 + 4, absolute);
      ++row;
      continue;
    }
    if (phase == 2) {
      store<unsigned>(work, span + 8, frame);
      store<unsigned>(work, span + 12, load<unsigned>(offers, off + 16));
      store<unsigned>(work, fish::batch::dac_members_at + s * 8, slot);
      store<unsigned>(work, fish::batch::dac_members_at + s * 8 + 4, absolute);
      ++row;
      continue;
    }
    if (phase == 1) {
      // Requests joining at different times can start partway through a block.
      // Each stops at its own cut while peers finish their useful frames.
      unsigned until_audio = frame ? quantum - (frame - 1) % quantum : 1;
      unsigned until_context = absolute + 1 < context ? context - 1 - absolute : 1;
      unsigned limit = until_audio < until_context ? until_audio : until_context;
      if (limit > audio_limit - frame) limit = audio_limit - frame;
      store<unsigned>(work, fish::batch::limits_at + s * 4, limit);
      if (steps < limit) steps = limit;
      onset |= frame == 0;
    }
    store<unsigned>(work, span + 8, row);
    store<unsigned>(work, span + 12, count);
    copy(offers, off + 24, work, fish::batch::current_at(rows) + bounded<max_rows>(row) * row_bytes, count * row_bytes);
    if (!phase) {
      copy(offers, off + 24 + row_bytes, work, fish::batch::next_at(rows) + bounded<max_rows>(row) * row_bytes, count * row_bytes);
      for (unsigned j = 0; j < count; j += fish::batch::query_tile_rows)
        store<unsigned>(work, fish::batch::query_tiles_at + 4 * tiles++, row + j);
    }
    for (unsigned j = 0; j < count; ++j) {
      unsigned addr = fish::batch::rows_at + bounded<max_rows>(row + j) * fish::batch::row_bytes;
      store<unsigned>(work, addr, slot);
      store<unsigned>(work, addr + 4, absolute + j);
      store<unsigned>(work, addr + 8, j);
      store<unsigned>(work, addr + 12, count);
    }
    store<unsigned>(work, fish::batch::members_at + s * 4, slot);
    store<float>(work, fish::batch::options_at + slot * 12, 0.7f);
    store<float>(work, fish::batch::options_at + slot * 12 + 4, 0.8f);
    store<unsigned>(work, fish::batch::options_at + slot * 12 + 8, 30);
    store<Size>(work, fish::batch::seeds_at + slot * 16, load<Size>(offers, off + 16));
    store<Size>(work, fish::batch::seeds_at + slot * 16 + 8, frame);
    store<unsigned>(work, fish::batch::dac_members_at + s * 8, slot);
    store<unsigned>(work, fish::batch::dac_members_at + s * 8 + 4, frame);
    row += count;
  }
  store<unsigned>(work, 0, row);
  store<unsigned>(work, 4, sequences);
  store<unsigned>(work, 12, tiles);
  if (wave) {
    store<unsigned>(work, 16, playback ? 1u : 0u);
    store<unsigned>(work, 20, playback ? start : 0u);
    store<unsigned>(work, 24, playback ? cursor - start : start);
  }
  if (phase == 1) {
    // Leave an admission opportunity halfway through a waveform block when
    // the prediction batch has an open lane. First audio takes one step.
    if (onset) steps = 1;
    else if (sequences < capacity && steps > quantum / 2) steps = quantum / 2;
    store<unsigned>(work, fish::batch::steps_at, steps);
    store<unsigned>(work, fish::batch::step_at, 0);
    store<unsigned>(work, fish::batch::original_rows_at, sequences);
  }
  return work;
}
Size fish_playback_position(Read state) {
  return play::ready<hop>(Size(load<unsigned>(state, 32)) * samples_per_frame, play::unity + load<unsigned>(state, rate_at));
}
unsigned fish_playback_count(Read work, unsigned ordinal) {
  return load<unsigned>(work, playback_rows + ordinal * sizeof(play::Row) + __builtin_offsetof(play::Row, count));
}
unsigned fish_playback_status_offset(Read work, unsigned ordinal) {
  return load<unsigned>(work, playback_rows + ordinal * sizeof(play::Row) + __builtin_offsetof(play::Row, destination)) - load<unsigned>(work, 20);
}
unsigned fish_finish(Bytes state, bool final) {
  if (final && load<unsigned>(state, rate_at) && load<unsigned>(state, 32)) {
    store<unsigned>(state, 12, draining_playback);
    return 0;
  }
  return unsigned(final);
}
unsigned fish_retire(Bytes state, Read work, unsigned ordinal, Read result) {
  unsigned count = load<unsigned>(work, fish::batch::spans_at + 16 * ordinal + 12);
  unsigned phase = load<unsigned>(work, 8);
  if (phase == playback_stage) return 1;
  if (phase == 3 || phase == 4) {
    unsigned published = load<unsigned>(state, 32) + count;
    store<unsigned>(state, 32, published);
    bool final = load<unsigned>(state, 36) != 0 && published == load<unsigned>(state, 8);
    return (count << 1) | fish_finish(state, final);
  }
  if (phase == transfer_stage) {
    store<unsigned>(state, 12, synthesis);
    return 0;
  }
  if (phase == 2) {
    unsigned at = load<unsigned>(state, 4), frames = load<unsigned>(state, 0);
    unsigned labels = load<unsigned>(state, label_count_at);
    unsigned source = ordinal * 16 * frame_bytes;
    copy(result, source, state, voice_codes_at(ro(state)) + at * frame_bytes, count * frame_bytes);
    if (labels < context) acoustic_rows(result, source, state, labels - frames + at, count);
    bool encoded = at + count == frames;
    store<unsigned>(state, 4, at + count);
    if (encoded) store<unsigned>(state, 12, ready_voice);
    return unsigned(encoded);
  }
  if (phase == 0) {
    unsigned consumed = load<unsigned>(state, 4) + count;
    store<unsigned>(state, 4, consumed);
    if (load<unsigned>(state, 12) == preparing_prefix && consumed == load<unsigned>(state, prefix_rows_at))
      store<unsigned>(state, 12, saving_prefix);
    return 0;
  }
  unsigned steps = load<unsigned>(work, fish::batch::steps_at);
  unsigned limit = load<unsigned>(work, fish::batch::limits_at + ordinal * 4);
  if (steps > limit) steps = limit;
  unsigned original_rows = load<unsigned>(work, fish::batch::original_rows_at);
  unsigned end = load<unsigned>(state, 0), frame = load<unsigned>(state, 8);
  unsigned published = load<unsigned>(state, 32);
  bool terminal = false;
  for (unsigned step = 0; step < steps && !terminal; ++step) {
    unsigned source = (step * original_rows + ordinal) * frame_bytes;
    terminal = load<unsigned short>(result, source) == fish::batch::end_code;
    if (!terminal) {
      copy(result, source, state, capture_at + (frame - published) * frame_bytes, frame_bytes);
      if (load<unsigned>(state, 24)) copy(result, source, state, accepted_at + frame * frame_bytes, frame_bytes);
      ++frame;
      // Only the newest accepted row can be a later cohort's input.
      if (step + 1 == steps) acoustic_rows(result, source, state, end - 1, 1);
      terminal = frame == audio_limit || end + frame >= context;
    }
  }
  store<unsigned>(state, 8, frame);
  if (terminal) store<unsigned>(state, 36, 1);
  return fish_finish(state, terminal && frame == published);
}
Bytes fish_completed_take(Read state) {
  if (load<unsigned>(state, 12) == ready_voice) return fish_reference(state);
  auto text = ro(slice(state, text_at, load<unsigned>(state, 28)));
  auto codes = ro(slice(state, accepted_at, load<unsigned>(state, 8) * 20));
  return fish_seal(text, codes);
}
