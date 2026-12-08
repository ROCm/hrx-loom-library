// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include "program/audio/playback_plan.h"
#include "program/speech/batch.h"
#include "program/speech/execution.h"
#include "program/speech/request.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

// The scheduler may move any request between packed rows. Offers carry actual
// prompt rows or positions in the resident acoustic stream.
// Publishing a waveform and sampling the next code advance different cursors.
namespace b = loom::buffer;
namespace t = loom::type;
using Bytes = t::buffer<unsigned char>;
using Read = t::buffer<const unsigned char>;
using Size = unsigned long long;

[[loom::import("input", "require")]] void fish_require(unsigned accepted, Read message);
struct Encoded {
  // Little-endian token IDs returned by the tokenizer.
  Read ids;
  // Number of valid token IDs.
  Size count;
};
[[loom::import("input", "encode")]] Encoded fish_encode(Read text, unsigned flags, Size limit);
void fish_write_tokens(Read ids, unsigned count, Bytes target, unsigned start);
int fish_line_speakers(Read line);
Size fish_open_record(Read records, Size origin, Size length);
Bytes fish_seal(Read text, Read acoustic);

namespace {
// The model-state word follows the source stage ordinals. Each request
// remembers its configured window through completion, independently of peers.
constexpr unsigned window_at = 52;
constexpr unsigned model_window_at = fish::batch::stage_count * sizeof(unsigned);
enum RequestKind : unsigned { synthesis, encoding_voice = 2, preparing_prefix, saving_prefix, restoring_prefix, ready_voice, draining_playback, draining_codes };
constexpr unsigned immediate_prediction = 1;
constexpr unsigned onset_stage = 3;
constexpr unsigned continued_stage = 4;
constexpr unsigned transfer_stage = 5;
constexpr unsigned playback_stage = 6;
constexpr unsigned waveform_stage = 7;
constexpr unsigned buffered_prediction = 8;
// Acoustic position up to which PCM has been published for this request.
constexpr unsigned published_at = 36;
constexpr unsigned rate_at = 40;
// Build a full packet of playback credit after emitting the first frame.
constexpr unsigned initial_frames = 1 + fish::batch::waveform_frames;
constexpr unsigned hop = fish::state::playback_hop;
constexpr unsigned samples_per_frame = fish::batch::samples_per_frame;
namespace play = audio::playback;
using Delivery = fish::batch::Delivery;
constexpr unsigned voice_offset_at = 56;
constexpr unsigned prefix_rows_at = 44;
// An enrollment keeps the true count even when its transcript exceeds the window.
// These two words are used for completion and publication only in synthesis state.
constexpr unsigned voice_label_count_at = 32;
constexpr unsigned max_rows = fish::batch::prompt_rows;
constexpr unsigned row_bytes = fish::batch::label_bytes;
constexpr unsigned header = 64;
constexpr unsigned quantum = fish::batch::frames_per_chunk;
constexpr unsigned frame_bytes = fish::batch::code_bytes;
// The reference encoder returns room for sixteen acoustic frames per row.
constexpr unsigned voice_row_bytes = 16 * frame_bytes;
constexpr unsigned prompt_end(unsigned prompt) { return header + prompt * row_bytes; }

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
unsigned whitespace(Read text, Size at) {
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
// A reference with a single explicit identity follows its request position.
// Multi-speaker performances retain their authored turns when reused as a
// portable reference. The original transcript always stays in the saved take.
Read bind_reference_tags(Read text, unsigned speaker, unsigned mask) {
  if (!mask || (mask & (mask - 1)) || mask == (1u << speaker)) return text;
  unsigned old_digits = mask >= (1u << 10) ? 2 : 1;
  unsigned new_digits = speaker >= 10 ? 2 : 1;
  Size length = size(text), count = 0;
  if (old_digits != new_digits) {
    for (Size i = 0; i < length; ++i) {
      if (load<unsigned char>(text, i) == '<' && starts(text, i, literal("<|speaker:"))) ++count;
    }
  }
  auto result = make(length - count * old_digits + count * new_digits);
  Size start = 0, written = 0;
  for (Size i = 0; i < length; ++i) {
    if (load<unsigned char>(text, i) != '<' || !starts(text, i, literal("<|speaker:"))) continue;
    Size digits = i + 10;
    copy(text, start, result, written, digits - start);
    written += digits - start;
    if (new_digits == 2) store<unsigned char>(result, written++, '1');
    store<unsigned char>(result, written++, '0' + speaker % 10);
    start = digits + old_digits;
    i = start + 1;
  }
  copy(text, start, result, written, length - start);
  return ro(result);
}
Read tagged(Read text, unsigned speaker, bool reference) {
  Size initial = 0;
  while (initial < size(text)) {
    unsigned w = whitespace(text, initial);
    if (!w) break;
    initial += w;
  }
  if (starts(text, initial, literal("<|speaker:"))) {
    if (!reference || !initial) return text;
    Size end = initial + 10;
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
// Build token rows once. Geometric growth depends on encoded input, while
// the limit controls which complete prompts this deployment can accept.
struct Prompt {
  // Private label rows, including the request header prefix.
  Bytes data;
  // Largest number of rows usable by this prompt.
  unsigned limit;

  bool reserve(Size rows) {
    if (rows > limit) return false;
    Size need = prompt_end(unsigned(rows));
    Size current = size(ro(data));
    if (current < need) {
      Size next = current * 2 < need ? need : current * 2;
      if (next > prompt_end(limit)) next = prompt_end(limit);
      auto replacement = make(next);
      copy(data, 0, replacement, 0, current);
      data = replacement;
    }
    return true;
  }

  Size append(Size row, Read text) {
    // Fish's byte BPE ordinarily emits at most one ID per UTF-8 byte.
    // Retain the exact count even for a tokenizer with expanding normalization.
    Size bound = size(text) + 1;
    auto encoded = fish_encode(text, 0, bound);
    if (encoded.count == bound) {
      auto measured = fish_encode(text, 0, ~Size{0});
      encoded = fish_encode(text, 0, measured.count);
    }
    Size end = row + encoded.count;
    if (reserve(end)) fish_write_tokens(encoded.ids, unsigned(encoded.count), data, unsigned(row));
    return end;
  }
};

Read decimal(Size value) {
  unsigned digits = 1;
  for (Size remaining = value; remaining >= 10; remaining /= 10) ++digits;
  auto string = make(digits);
  while (digits) {
    store<unsigned char>(string, --digits, '0' + value % 10);
    value /= 10;
  }
  return ro(string);
}

void require_prompt(Size positions, unsigned limit) {
  if (positions >= limit) {
    auto message = join(join(literal("speech prompt uses "), decimal(positions)),
                        join(literal(" positions; context_capacity is "), decimal(limit)));
    check(false, join(message, literal(". At least one more position is needed for audio. Shorten the history or increase context_capacity.")));
  }
}
Read reference_text(Read line, unsigned speaker, unsigned mask) {
  line = bind_reference_tags(line, speaker, mask);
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
Size user(Prompt& state, Size row, Read text) {
  row = state.append(row, literal("<|im_start|>user\n"));
  row = state.append(row, tagged(text, 0, false));
  row = state.append(row, literal("<|im_end|>\n"));
  return state.append(row, literal("<|im_start|>assistant\n<|voice|>"));
}
Size append_reference(Prompt& state, Size row, Read transcript, unsigned speaker, Read codes, Size origin, unsigned frames) {
  check(speaker < 16, literal("Drama accepts at most sixteen ordered voice references"));
  row = state.append(row, reference_text(transcript, speaker, unsigned(fish_line_speakers(transcript))));
  if (state.reserve(row + frames)) acoustic_rows(codes, origin, state.data, unsigned(row), frames);
  return row + frames;
}
struct PromptEnd {
  // First free prompt row after all records.
  Size row;
  // Number of bound references available to the directed line.
  unsigned speakers;
};
PromptEnd records(Prompt& dst, Size row, Read packed, bool is_reference, unsigned which) {
  Size pos = 0;
  while (pos < size(packed)) {
    check(size(packed) - pos >= 8, literal("incomplete Fish take length"));
    Size len = load<Size>(packed, pos);
    pos += 8;
    check(len <= size(packed) - pos, literal("truncated Fish take"));
    Size txt = fish_open_record(packed, pos, len);
    Read line = ro(slice(packed, txt, pos + len - txt));
    unsigned frames = unsigned((txt - pos - 16) / frame_bytes);
    if (is_reference) {
      row = append_reference(dst, row, line, which++, packed, pos + 16, frames);
    } else {
      row = user(dst, row, line);
      if (dst.reserve(row + frames)) acoustic_rows(packed, pos + 16, dst.data, unsigned(row), frames);
      row = dst.append(row + frames, literal("<|im_end|>\n"));
    }
    pos += len;
  }
  return {row, which};
}
// A voice whose transcript fills the context can still be exported as a take.
// Its resident state contains just the portable codes and text in that case.
unsigned voice_codes_at(Read state) {
  Size labels = load<Size>(state, voice_label_count_at);
  return header + (labels < load<unsigned>(state, window_at) ? unsigned(labels) * row_bytes : 0);
}
}  // namespace

Bytes fish_open_voice(Read model, Read transcript, Size samples) {
  unsigned context = load<unsigned>(model, model_window_at);
  int speakers = fish_line_speakers(transcript);
  check(speakers >= 0,
        literal("Fish voice preparation requires the directed transcript of the recording"));
  check(!(unsigned(speakers) & (unsigned(speakers) - 1)), literal("register one speaker per Fish voice recording"));
  check(samples != 0, literal("Fish voice recording is empty"));
  Size count = (samples - 1) / samples_per_frame + 1;
  if (count > context) {
    check(false, join(join(literal("Fish voice recording uses "), decimal(count)), join(literal(" acoustic positions; context_capacity is "), decimal(context))));
  }
  unsigned frames = unsigned(count);
  Prompt prompt{make(header), frames < context ? context - 1 - frames : 0};
  Size row = prompt.append(0, literal("<|im_start|>system\n"));
  row = prompt.append(row, introduction(true));
  row = prompt.append(row, reference_text(transcript, 0, unsigned(speakers)));
  Size labels = row + frames;
  unsigned codes_at = header + (labels < context ? unsigned(labels) * row_bytes : 0);
  auto state = make(codes_at + frames * frame_bytes + size(transcript));
  unsigned prefix = 0;
  if (labels < context) {
    copy(prompt.data, header, state, header, unsigned(row) * row_bytes);
    // The acoustic tower needs the next label as well. Short voices end at a
    // whole attention tile. Longer voices save whole prompt submissions so
    // the first performance can process the tail together with its own text.
    unsigned available = unsigned(labels) - 1;
    unsigned alignment = available >= max_rows ? max_rows : fish::batch::query_tile_rows;
    prefix = available - available % alignment;
  }
  store<unsigned>(state, 0, frames);
  store<unsigned>(state, 4, 0);
  store<unsigned>(state, 8, 0);
  store<unsigned>(state, 12, encoding_voice);
  store<unsigned>(state, 16, unsigned(samples));
  store<Size>(state, 24, size(transcript));
  store<unsigned>(state, prefix_rows_at, prefix);
  store<unsigned>(state, rate_at, 0);
  store<Size>(state, voice_label_count_at, labels);
  store<unsigned>(state, window_at, context);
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
  return fish_seal(ro(slice(state, at + bytes, load<Size>(state, 24))), ro(slice(state, at, bytes)));
}

speech::ContextRequest speech_prepare_request_v5(Read model, Read text, [[loom::access("read")]] speech::Voices voices,
                                                   Read direction, Size seed, float speed, Read references, Read history,
                                                   unsigned capture) {
  auto count = loom::view::dim<0>(voices);
  check(count <= t::index{16}, literal("Drama accepts at most sixteen ordered voice references"));
  unsigned named = static_cast<unsigned>(static_cast<long long>(count));
  check(speed >= 0.25f && speed <= 4.f, literal("playback speed must be between 0.25 and 4"));
  int speakers = fish_line_speakers(text);
  check(speakers >= 0, literal("invalid directed Fish line or reserved prompt token"));
  if (size(direction)) {
    int cues = fish_line_speakers(direction);
    check(cues >= 0, literal("invalid Fish stage direction"));
    speakers |= cues;
    auto cue = join(join(literal("["), direction), literal("] "));
    Size begin = 0;
    while (begin < size(text)) {
      unsigned step = whitespace(text, begin);
      if (!step) break;
      begin += step;
    }
    if (starts(text, begin, literal("<|speaker:"))) {
      Size end = begin + 10;
      while (load<unsigned char>(text, end) != '>') ++end;
      ++end;
      Size body = end;
      if (body < size(text)) body += whitespace(text, body);
      text =
          join(join(ro(slice(text, 0, end)), literal(" ")), join(cue, ro(slice(text, body, size(text) - body))));
    } else {
      text = join(cue, text);
    }
  }
  unsigned context = load<unsigned>(model, model_window_at);
  Prompt prompt{make(header), context - 1};
  unsigned prefix = 0;
  Size row;
  if (named) {
    Read voice = speech::voice(t::index{0}, voices);
    Size labels = load<Size>(voice, voice_label_count_at);
    if (prompt.reserve(labels)) {
      prefix = load<unsigned>(voice, prefix_rows_at);
      unsigned tail_at = header + prefix * row_bytes;
      copy(voice, tail_at, prompt.data, tail_at, (labels - prefix) * row_bytes);
    }
    row = labels;
    // Only the first speaker occupies its enrollment prompt position. Later
    // speakers contribute their saved acoustic codes under their new tags.
    for (unsigned i = 1; i < named; ++i) {
      Read next = speech::voice(t::index{static_cast<long long>(i)}, voices);
      unsigned at = voice_codes_at(next), frames = load<unsigned>(next, 0);
      Read transcript = ro(slice(next, at + frames * frame_bytes, load<Size>(next, 24)));
      row = append_reference(prompt, row, transcript, i, next, at, frames);
    }
  } else {
    row = prompt.append(0, literal("<|im_start|>system\n"));
    row = prompt.append(row, introduction(size(references) != 0));
  }
  auto cast = records(prompt, row, references, true, named);
  check(unsigned(speakers) < (1u << cast.speakers), literal("Fish speaker tag is outside this request's ordered voice references"));
  row = cast.row;
  row = prompt.append(row, literal("<|im_end|>\n"));
  row = records(prompt, row, history, false, 0).row;
  row = user(prompt, row, text);
  require_prompt(row, context);
  unsigned rows = unsigned(row);
  auto state = prompt.data;
  if (capture) {
    auto captured = make(prompt_end(rows) + size(text));
    copy(state, header, captured, header, rows * row_bytes);
    copy(text, 0, captured, prompt_end(rows), size(text));
    state = captured;
  }
  store<unsigned>(state, 0, rows);
  store<unsigned>(state, 4, prefix);
  store<unsigned>(state, 8, 0);
  store<unsigned>(state, 12, prefix ? restoring_prefix : synthesis);
  store<Size>(state, 16, seed);
  store<Size>(state, 24, capture ? size(text) : 0);
  store<unsigned>(state, 32, 0);
  store<unsigned>(state, published_at, 0);
  store<unsigned>(state, rate_at, play::rate(speed) - play::unity);
  store<unsigned>(state, prefix_rows_at, prefix);
  store<unsigned>(state, window_at, context);
  return {state, literal(""), named ? 0LL : -1LL, Size(rows) * fish::state::kv_position_bytes};
}

// The first prediction consumes the final prompt row. Later offers carry
// positions only; both prediction and the DAC read resident acoustic codes.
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
  unsigned published = load<unsigned>(state, published_at);
  // A partial packet can be rendered only after EOS. The causal filter may
  // pad past that point, and no later prediction will use that history.
  if (kind == draining_codes || (kind == synthesis && frame - published == fish::batch::waveform_frames)) {
    auto offer = make(16);
    store<unsigned>(offer, 0, waveform_stage);
    store<unsigned>(offer, 4, 1);
    store<unsigned>(offer, 8, published);
    store<unsigned>(offer, 12, frame - published);
    return offer;
  }
  if (kind == preparing_prefix) end = load<unsigned>(state, prefix_rows_at) + 1;
  if (kind == draining_playback) {
    auto offer = make(32);
    store<unsigned>(offer, 0, playback_stage);
    store<unsigned>(offer, 4, 1);
    store<unsigned>(offer, 8, frame);
    store<unsigned>(offer, 12, frame);
    store<unsigned>(offer, 24, load<unsigned>(state, rate_at));
    return offer;
  }
  bool prefill = at + 1 < end;
  unsigned remaining = prefill ? end - at - 1 : 0;
  unsigned count = prefill ? (remaining < max_rows ? remaining : max_rows) : 1;
  unsigned labels = prefill ? count + 1 : frame == 0 ? 1 : 0;
  unsigned payload = prefill ? 24 : 32;
  auto offer = make(payload + labels * row_bytes);
  bool buffered = frame != published;
  store<unsigned>(offer, 0, prefill ? 0u : buffered ? buffered_prediction : immediate_prediction);
  store<unsigned>(offer, 4, count);
  store<unsigned>(offer, 8, prefill ? at : end - 1 + frame);
  store<unsigned>(offer, 12, frame);
  store<Size>(offer, 16, load<Size>(state, 16));
  if (!prefill) {
    store<unsigned>(offer, 24, load<unsigned>(state, rate_at));
    store<unsigned>(offer, 28, unsigned(load<Size>(state, 24) != 0));
  }
  if (labels) copy(state, header + (prefill ? at : end - 1) * row_bytes, offer, payload, labels * row_bytes);
  return offer;
}

// The numerical work does not advance until retirement. Repeated offers
// borrow the same immutable audio and reuse already grown capture storage.
struct Work {
  // Compact payload offered to the next compatible batch.
  Bytes offer;
  // Work units in the batch budget.
  Size units;
  // Compatible numerical stage.
  Size stage;
  // Host request state retained for the next scheduler turn.
  Bytes state;
  // Total live KV bytes required before this work executes.
  Size required;
};
Work speech_prepare_work_v5(Read, Bytes state, Read payload) {
  auto offer = fish_offer(ro(state));
  unsigned phase = load<unsigned>(offer, 0);
  unsigned count = load<unsigned>(offer, 4);
  Size required = 0;
  if (phase == 2) {
    const Size sample = Size(load<unsigned>(offer, 8)) * samples_per_frame;
    const Size samples = size(payload) / sizeof(float) - sample;
    const Size tile = Size(load<unsigned>(offer, 16)) * samples_per_frame;
    const Size bytes = (samples < tile ? samples : tile) * sizeof(float);
    auto window = make(24 + bytes);
    copy(offer, 0, window, 0, 24);
    copy(payload, sample * sizeof(float), window, 24, bytes);
    offer = window;
  } else if (phase == immediate_prediction || phase == buffered_prediction) {
    unsigned prompt = load<unsigned>(state, 0), frames = load<unsigned>(state, 8);
    unsigned context = load<unsigned>(state, window_at);
    unsigned needed = prompt + frames + quantum;
    if (needed > context) needed = context;
    // Map complete attention tiles on demand. The final tile ends at the
    // configured context, including contexts smaller than one tile.
    unsigned tile = fish::batch::query_tile_rows;
    unsigned through = ((needed + tile - 1) / tile) * tile;
    required = Size(through < context ? through : context) * fish::state::kv_position_bytes;
    Size text = load<Size>(state, 24);
    if (text) {
      Size first = prompt_end(prompt) + text;
      Size live = Size(frames) * frame_bytes;
      Size capacity = size(ro(state)) - first;
      Size need = Size(needed - prompt) * frame_bytes;
      if (capacity < need) {
        Size next = capacity * 2 < need ? need : capacity * 2;
        Size maximum = Size(context - prompt) * frame_bytes;
        auto replacement = make(first + (next < maximum ? next : maximum));
        copy(state, 0, replacement, 0, first + live);
        state = replacement;
      }
    }
  }
  return {offer, count, phase, state, required};
}

// Both delivery phases can use the four-frame predictor for a full solo
// quantum. The original phase still determines when the waveform is rendered.
unsigned fish_execution_role(Read plan, unsigned phase) {
  if (phase != immediate_prediction && phase != buffered_prediction) return phase;
  bool full = load<unsigned>(plan, fish::batch::steps_at) == fish::batch::frames_per_chunk;
  bool solo = load<unsigned>(plan, 4) == 1;
  return full && solo ? buffered_prediction : immediate_prediction;
}

Bytes fish_cohort(speech::ContextBatch batch, unsigned context_limit) {
  auto offers = batch.offers;
  const unsigned capacity = fish::batch::request_capacity;
  unsigned sequences = unsigned(batch.size()), row = 0;
  loom::assume(sequences <= capacity);
  // All offers selected by the service have the same stage tag.
  Size first = batch[0].work_offset;
  unsigned phase = load<unsigned>(offers, first);
  // Peers already share waveform weights across their packed rows. A single
  // native-speed voice can share those weights across time instead.
  if (sequences == 1 && phase == immediate_prediction && load<unsigned>(offers, first + 12) >= initial_frames &&
      !load<unsigned>(offers, first + 24)) phase = buffered_prediction;
  unsigned rows = phase == 0 ? max_rows : fish::batch::batch_rows();
  unsigned tiles = 0;
  bool predict = phase == immediate_prediction || phase == buffered_prediction, drain = phase == playback_stage;
  bool waveform = phase == waveform_stage;
  unsigned width = waveform ? fish::batch::waveform_frames : predict ? quantum : 0;
  bool captures = false;
  bool playback = drain;
  if (predict) {
    for (unsigned s = 0; s < sequences; ++s) {
      Size off = batch[s].work_offset;
      if (!load<unsigned>(offers, off + 12)) width = 1;
      playback |= load<unsigned>(offers, off + 24) != 0;
      captures |= load<unsigned>(offers, off + 28) != 0;
    }
  }
  unsigned native_samples = width * samples_per_frame;
  unsigned native_stride = unsigned(play::native_row_bytes(native_samples));
  unsigned record = predict ? fish::batch::result_header + (captures ? width * frame_bytes : 0u) : 0u;
  unsigned metadata = sequences * record;
  unsigned native_end = fish::batch::pcm_at() + sequences * native_stride;
  unsigned start = drain ? 0 : playback ? native_end : fish::batch::pcm_at() - metadata;
  unsigned cursor = playback || phase == buffered_prediction ? start + metadata : native_end;
  auto work = make(phase == 0 ? fish::batch::prompt_bytes() : predict || drain ?
                   fish::batch::prediction_bytes() + (playback ? sequences * sizeof(play::Row) : 0) : phase == 2 ? fish::batch::rows_at() + sequences * fish::batch::reference_tile_bytes : fish::batch::rows_at());
  store<unsigned>(work, 8, phase);
  unsigned capture_word = 0;
  for (unsigned s = 0; s < sequences; ++s) {
    auto member = batch[s];
    unsigned slot = unsigned(member.resident_row);
    loom::assume(slot < capacity);
    Size off = member.work_offset;
    unsigned count = bounded<max_rows + 1>(load<unsigned>(offers, off + 4));
    unsigned context = unsigned(member.state_length / fish::state::kv_position_bytes);
    unsigned cache_entry = fish::batch::cache_at() + slot * sizeof(fish::batch::Cache);
    store<Size>(work, cache_entry, member.state_offset);
    store<Size>(work, cache_entry + sizeof(Size), context);
    unsigned span = fish::batch::spans_at() + s * sizeof(fish::batch::VoiceTransfer);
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
      unsigned rate = load<unsigned>(offers, off + 24) + play::unity;
      cursor += play::plan512(work, fish::batch::prediction_bytes() + s * sizeof(play::Row), history,
                              fish::batch::pcm_at() + s * native_stride, native_samples, native_samples,
                              cursor, Size(frame) * samples_per_frame, rate, drain);
    }
    if (drain) {
      ++row;
      continue;
    }
    if (phase == 2) {
      Size bytes = member.work_length - 24;
      Size output = fish::batch::rows_at() + Size(s) * fish::batch::reference_tile_bytes;
      copy(offers, off + 24, work, output, bytes);
      b::fill(static_cast<unsigned char>(0), work, extent(output + bytes), extent(fish::batch::reference_tile_bytes - bytes));
    }
    if (waveform || phase == 2) {
      store<unsigned>(work, span + 8, waveform ? s : frame);
      store<unsigned>(work, span + 12, waveform ? frame : load<unsigned>(offers, off + 16));
      store<unsigned>(work, fish::batch::dac_members_at() + s * 8, slot);
      store<unsigned>(work, fish::batch::dac_members_at() + s * 8 + 4, absolute);
      ++row;
      continue;
    }
    if (predict) {
      if (load<unsigned>(offers, off + 28)) capture_word |= 1u << (s % 32);
      if (s % 32 == 31 || s + 1 == sequences) {
        store<unsigned>(work, fish::batch::capture_at() + (s / 32) * sizeof(unsigned), capture_word);
        capture_word = 0;
      }
      unsigned until_context = context_limit - 1 - absolute;
      unsigned limit = width < until_context ? width : until_context;

      store<unsigned>(work, fish::batch::limits_at + s * 4, limit);
      store<unsigned>(work, fish::batch::accepted_counts_at() + s * 4, 0u);
    }
    store<unsigned>(work, span + 8, row);
    store<unsigned>(work, span + 12, count);
    if (!phase || !frame) copy(offers, off + (predict ? 32 : 24), work, fish::batch::current_at(rows) + bounded<max_rows>(row) * row_bytes, count * row_bytes);
    if (!phase) {
      copy(offers, off + 24 + row_bytes, work, fish::batch::next_at(rows) + bounded<max_rows>(row) * row_bytes, count * row_bytes);
      for (unsigned j = 0; j < count; j += fish::batch::query_tile_rows)
        store<unsigned>(work, fish::batch::query_tiles_at() + 4 * tiles++, row + j);
    }
    for (unsigned j = 0; j < count; ++j) {
      unsigned addr = fish::batch::rows_at() + bounded<max_rows>(row + j) * fish::batch::row_bytes;
      store<unsigned>(work, addr, slot);
      store<unsigned>(work, addr + 4, absolute + j);
      store<unsigned>(work, addr + 8, j);
      store<unsigned>(work, addr + 12, count);
    }
    store<unsigned>(work, fish::batch::members_at() + s * 4, slot);
    store<float>(work, fish::batch::options_at() + slot * 12, 0.7f);
    store<float>(work, fish::batch::options_at() + slot * 12 + 4, 0.8f);
    store<unsigned>(work, fish::batch::options_at() + slot * 12 + 8, 30);
    store<Size>(work, fish::batch::seeds_at() + slot * 16, load<Size>(offers, off + 16));
    store<Size>(work, fish::batch::seeds_at() + slot * 16 + 8, frame);
    store<unsigned>(work, fish::batch::dac_members_at() + s * 8, slot);
    store<unsigned>(work, fish::batch::dac_members_at() + s * 8 + 4, frame);
    row += count;
  }
  store<unsigned>(work, 0, row);
  store<unsigned>(work, 4, sequences);
  store<unsigned>(work, 12, tiles);
  if (predict || drain || waveform) {
    const unsigned at = fish::batch::delivery_at();
    store<unsigned>(work, at + __builtin_offsetof(Delivery, width), width);
    store<unsigned>(work, at + __builtin_offsetof(Delivery, playback), unsigned(playback));
    store<unsigned>(work, at + __builtin_offsetof(Delivery, record_bytes), record);
    store<unsigned>(work, at + __builtin_offsetof(Delivery, origin), start);
    store<unsigned>(work, at + __builtin_offsetof(Delivery, length), cursor - start);
  }
  if (predict) {
    store<unsigned>(work, fish::batch::steps_at, width);
    store<unsigned>(work, fish::batch::step_at, 0);
    store<unsigned>(work, fish::batch::original_rows_at, sequences);
  }
  return work;
}

LOOM_TEMPLATE_DEF(speech::pack_context)
speech::PackedBatch fish_pack(Read model, speech::ContextBatch batch) {
  auto packet = fish_cohort(batch, load<unsigned>(model, model_window_at));
  copy(model, 0, packet, fish::batch::stages_at(), fish::batch::stage_count * sizeof(unsigned));
  return {packet, packet};
}

LOOM_TEMPLATE_DEF(speech::forward)
void fish_forward(Read plan, speech::Execution execution) {
  auto stages = b::view<fish::batch::stage_count>(b::cast<const unsigned>(plan), t::offset{fish::batch::stages_at()}, {});
  unsigned phase = load<unsigned>(plan, 8);
  unsigned role = fish_execution_role(plan, phase);
  unsigned stage = stages[bounded<fish::batch::stage_count>(role)];
  execution.dispatch(stage);
  if (role == immediate_prediction) {
    unsigned steps = load<unsigned>(plan, fish::batch::steps_at);
    for (unsigned step = 1; step < steps; ++step) execution.dispatch(stage);
  }
  if (phase == immediate_prediction) {
    auto wave = load<unsigned>(plan, fish::batch::steps_at) == 1 ? onset_stage : continued_stage;
    execution.dispatch(stages[wave]);
  }

  bool predicts = phase == immediate_prediction || phase == buffered_prediction;
  if (predicts || phase == playback_stage || phase == waveform_stage) {
    const unsigned at = fish::batch::delivery_at();
    if (predicts && load<unsigned>(plan, at + __builtin_offsetof(Delivery, playback)))
      execution.dispatch(stages[playback_stage]);
    execution.feedback(load<unsigned>(plan, at + __builtin_offsetof(Delivery, origin)),
                       load<unsigned>(plan, at + __builtin_offsetof(Delivery, length)));
  } else if (phase == encoding_voice) {
    execution.feedback(0, Size(load<unsigned>(plan, 4)) * voice_row_bytes);
  }
}

Size fish_playback_position(Read state) {
  return play::ready<hop>(Size(load<unsigned>(state, published_at)) * samples_per_frame, play::unity + load<unsigned>(state, rate_at));
}
unsigned fish_playback_count(Read work, unsigned ordinal) {
  return load<unsigned>(work, fish::batch::prediction_bytes() + ordinal * sizeof(play::Row) + __builtin_offsetof(play::Row, count));
}
unsigned fish_playback_status_offset(Read work, unsigned ordinal) {
  return load<unsigned>(work, fish::batch::prediction_bytes() + ordinal * sizeof(play::Row) + __builtin_offsetof(play::Row, destination)) - load<unsigned>(work, fish::batch::delivery_at() + __builtin_offsetof(Delivery, origin));
}
unsigned fish_finish(Bytes state, bool final) {
  if (final && load<unsigned>(state, rate_at) && load<unsigned>(state, 8)) {
    store<unsigned>(state, 12, draining_playback);
    return 0;
  }
  return unsigned(final);
}
unsigned fish_retire(Bytes state, Read work, unsigned ordinal, Read result) {
  unsigned count = load<unsigned>(work, fish::batch::spans_at() + 16 * ordinal + 12);
  unsigned phase = load<unsigned>(work, 8);
  if (phase == waveform_stage) {
    unsigned generated = load<unsigned>(state, 8);
    store<unsigned>(state, published_at, generated);
    return unsigned(load<unsigned>(state, 12) == draining_codes);
  }
  if (phase == playback_stage) return 1;
  if (phase == transfer_stage) {
    store<unsigned>(state, 12, synthesis);
    return 0;
  }
  if (phase == 2) {
    unsigned at = load<unsigned>(state, 4), frames = load<unsigned>(state, 0);
    Size labels = load<Size>(state, voice_label_count_at);
    unsigned source = ordinal * voice_row_bytes;
    copy(result, source, state, voice_codes_at(ro(state)) + at * frame_bytes, count * frame_bytes);
    if (labels < load<unsigned>(state, window_at)) acoustic_rows(result, source, state, unsigned(labels) - frames + at, count);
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
  unsigned bytes = load<unsigned>(work, fish::batch::delivery_at() + __builtin_offsetof(Delivery, record_bytes));
  unsigned record = ordinal * bytes;
  unsigned accepted = load<unsigned>(result, record);
  unsigned frame = load<unsigned>(state, 8);
  if (load<Size>(state, 24) && accepted)
    copy(result, record + fish::batch::result_header, state, prompt_end(load<unsigned>(state, 0)) + load<Size>(state, 24) + Size(frame) * frame_bytes, accepted * frame_bytes);
  frame += accepted;
  store<unsigned>(state, 8, frame);
  unsigned limit = load<unsigned>(work, fish::batch::limits_at + ordinal * 4);
  bool exhausted = accepted == limit && load<unsigned>(state, 0) + frame >= load<unsigned>(state, window_at);
  store<unsigned>(state, 32, unsigned(exhausted));
  bool final = accepted < limit || exhausted;
  if (phase != buffered_prediction) store<unsigned>(state, published_at, frame);
  if (final && load<unsigned>(state, published_at) < frame) {
    store<unsigned>(state, 12, draining_codes);
    return 0;
  }
  return fish_finish(state, final);
}
Bytes fish_completed_take(Read state) {
  if (load<unsigned>(state, 12) == ready_voice) return fish_reference(state);
  auto text = ro(slice(state, prompt_end(load<unsigned>(state, 0)), load<Size>(state, 24)));
  auto codes = ro(slice(state, prompt_end(load<unsigned>(state, 0)) + load<Size>(state, 24), load<unsigned>(state, 8) * frame_bytes));
  return fish_seal(text, codes);
}

// Only the final stream event needs usage. Acoustic positions differ from
// the delivered PCM sample count whenever playback speed changes.
struct Usage {
  // Zero while running, one at EOS, two at context exhaustion.
  unsigned reason;
  // Positions consumed by the complete conditioning prompt.
  Size prompt;
  // Accepted acoustic positions at the time of completion.
  Size generated;
};
Usage fish_usage(Read state, unsigned done) {
  if (!done || load<unsigned>(state, 12) == ready_voice) return {done, 0, 0};
  return {load<unsigned>(state, 32) ? 2u : 1u, load<unsigned>(state, 0), load<unsigned>(state, 8)};
}
