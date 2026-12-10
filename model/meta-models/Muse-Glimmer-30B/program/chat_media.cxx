// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/meta-models/Muse-Glimmer-30B/program/chat_media.h"
#include "model/meta-models/Muse-Glimmer-30B/program/vision_geometry.h"

namespace muse::chat {
using namespace text::json;
#define STR(value) loom::buffer::root(loom::buffer::constant(value))

[[loom::import("json", "format_f64")]] Bytes format_time(double value, int fractional_digits);

namespace {
// The publisher accepts four spellings of “effort” and treats an existing
// strength directive case-insensitively. Other text retains its original bytes.
bool system_content(Writer& out, Bytes value, Slice range) {
  Size size = range.begin + range.length, copied = range.begin;
  bool given = false;
  for (Size p = range.begin; p + 16 <= size; ++p) {
    Byte b = byte(value, p);
    if (b != 'r' && b != 'R') continue;
    Bytes match = STR("reasoning strength");
    if (p + length(match) <= size) {
      bool same = true;
      for (Size j = 0; j < length(match); ++j) {
        Byte c = byte(value, p + j);
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != byte(match, j)) { same = false; break; }
      }
      if (same) given = true;
    }
    Bytes replacement = STR("");
    if (equals_range(value, {p, 16}, STR("Reasoning effort"))) replacement = STR("Reasoning strength");
    else if (equals_range(value, {p, 16}, STR("Reasoning Effort"))) replacement = STR("Reasoning Strength");
    else if (equals_range(value, {p, 16}, STR("reasoning effort"))) replacement = STR("reasoning strength");
    else if (equals_range(value, {p, 16}, STR("REASONING EFFORT"))) replacement = STR("REASONING STRENGTH");
    if (!length(replacement)) continue;
    out.append(value, {copied, p - copied}); out.append(replacement);
    copied = p + 16; p = copied - 1; given = true;
  }
  out.append(value, {copied, size - copied});
  return given;
}

struct Envelope {
  // Decoded assistant reasoning from this message, preceding its main channel.
  Bytes reasoning;
  // Storage for the role label and optional reasoning channel.
  Bytes header;
  // Leading bytes in header.
  Slice prefix;
  // Storage for the optional system directive and the turn terminator.
  Bytes trailer;
  // Default reasoning line used when an explicit system body omits its own.
  Slice default_strength;
  // Required trailing bytes, including schemas on system turns.
  Slice suffix;
};

// Fill a run of visual markers with disjoint bulk copies.
// Even the full 4096-row grid needs at most twelve copies after its seed.
void repeat(Writer& out, Bytes token, unsigned rows) {
  Size total = rows * length(token);
  out.reserve(total);
  Size begin = out.used;
  out.append(token);
  for (Size written = length(token); written < total;) {
    Size chunk = written < total - written ? written : total - written;
    loom::buffer::copy(out.output, at(begin), out.output, at(begin + written), at(chunk));
    written += chunk;
  }
  out.used = begin + total;
}

template <bool with_video>
Fragment render(Envelope envelope, Bytes content, Bytes parts, Bytes frames, Size part_count, unsigned image_budget, unsigned video_budget) {
  // Every still and every successive pair of video frames owns one record.
  // An odd final frame gets a one-plane record and the repeated-frame filter.
  const unsigned frame_count = unsigned(length(frames) / 16);
  Size thought = length(envelope.reasoning);
  Writer out = writer(envelope.prefix.length + length(content) + envelope.default_strength.length + envelope.suffix.length + thought);
  if (thought) {
    out.append(STR("<|start|>assistant to=self<|message|>"));
    out.append(envelope.reasoning);
    out.append(STR("<|eom|>"));
  }
  out.append(envelope.header, envelope.prefix);
  if (!frame_count) {
    bool has_strength = false;
    if (envelope.default_strength.length) has_strength = system_content(out, content, {0, length(content)});
    else out.append(content);
    if (!has_strength) out.append(envelope.trailer, envelope.default_strength);
    out.append(envelope.trailer, envelope.suffix);
    return {out.finish(), STR(""), 0};
  }
  bool has_strength = false;
  unsigned groups = frame_count;
  if constexpr (with_video) {
    for (Size i = 0; i < part_count; ++i) {
      auto part = loom::buffer::view<6>(loom::buffer::cast<const unsigned>(parts), at(i * 24), {});
      groups -= part[4] / 2;
    }
  }
  Size metadata = Size(groups) * 28;
  Storage directory = storage(metadata + groups * 8);
  unsigned group = 0;
  for (Size i = 0; i < part_count; ++i) {
    auto part = loom::buffer::view<6>(loom::buffer::cast<const unsigned>(parts), at(i * 24), {});
    if (part[0] == 0) {
      Slice text = {part[1], part[2]};
      if (envelope.default_strength.length) {
        // A directive may span adjacent text parts. A real photo separates them.
        while (i + 1 < part_count) {
          auto next = loom::buffer::view<3>(loom::buffer::cast<const unsigned>(parts), at((i + 1) * 24), {});
          if (next[0] != 0) break;
          text.length += next[2];
          ++i;
        }
        if (system_content(out, content, text)) has_strength = true;
      } else {
        out.append(content, text);
      }
      continue;
    }
    bool video = part[0] == 2;
    if constexpr (!with_video) {
      if (video) return {STR("This Muse registration accepts still images only"), STR(""), -1};
    }
    unsigned first = part[3], count = with_video && video ? part[4] : 1;
    // Native inspection supplies disjoint, message-local frame ranges.
    loom::assume(first < frame_count);
    loom::assume(count > 0 && count <= frame_count - first);
    auto words = loom::buffer::cast<const unsigned>(frames);
    auto geometry = loom::buffer::view<2>(words, at(Size(first) * 16), {});
    unsigned width = geometry[0], height = geometry[1];
    for (unsigned j = 1; j < count; ++j) {
      unsigned frame = first + j;
      loom::assume(frame < frame_count);
      auto next = loom::buffer::view<2>(words, at(Size(frame) * 16), {});
      if (next[0] != width || next[1] != height) return {STR("Muse video frames in one clip must have the same display dimensions"), STR(""), -1};
    }
    auto grid = vision::image_grid(width, height, video ? video_budget : image_budget);
    unsigned rows = grid.columns * grid.rows;
    out.append(video ? STR("<|vid_start|>") : STR("<|image_start|>"));
    for (unsigned j = 0; j < count; j += 2) {
      unsigned frame = first + j;
      loom::assume(frame < frame_count);
      if constexpr (with_video) {
        if (video) {
          if (j) out.append(STR("<|vid_frame_separator|>"));
          auto time = loom::buffer::view<1>(loom::buffer::cast<const double>(frames), at(Size(frame) * 16 + 8), {});
          out.append(STR("Time: ")); out.append(format_time(time[0], 1)); out.put('s');
        }
      }
      Size begin = out.used;
      repeat(out, video ? STR("<|video|>") : STR("<|patch|>"), rows);
      // The native frame ordinal already indexes stills. Paired frames share
      // one projection, so video registrations use the compact group ordinal.
      unsigned ordinal = with_video ? group : first;
      loom::assume(ordinal < groups);
      Size shape_offset = metadata + Size(ordinal) * 8;
      auto marker = loom::buffer::view<7>(loom::buffer::cast<unsigned>(directory), at(Size(ordinal) * 28), {});
      marker[0] = frame;
      marker[1] = j + 1 < count ? 2u : 1u;
      marker[2] = unsigned(begin);
      marker[3] = unsigned(out.used - begin);
      marker[4] = rows;
      marker[5] = unsigned(shape_offset);
      marker[6] = 8;
      auto shape = loom::buffer::view<2>(loom::buffer::cast<unsigned>(directory), at(shape_offset), {});
      shape[0] = grid.columns * 28;
      shape[1] = grid.rows * 28;
      if constexpr (with_video) ++group;
    }
    out.append(video ? STR("<|vid_end|>") : STR("<|image_end|>"));
  }
  if (!has_strength) out.append(envelope.trailer, envelope.default_strength);
  out.append(envelope.trailer, envelope.suffix);
  return {out.finish(), read_only(directory), groups};
}
}  // namespace

Fragment stills(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned budget) {
  Envelope framing = {STR(""), prefix, {0, length(prefix)}, suffix, {0, 0}, {0, length(suffix)}};
  return render<false>(framing, content, parts, frames, part_count, budget, 0);
}

Fragment message(Bytes context, Size ordinal, Bytes content, Bytes parts, Bytes frames, Size part_count, Bytes reasoning, Bytes calls, Bytes role, unsigned image_budget, unsigned video_budget) {
  auto cuts = message_bounds(loom::buffer::cast<const Size>(context), ordinal);
  bool assistant = (length(reasoning) || length(calls)) && equal(role, STR("assistant"));
  Envelope framing = {assistant ? reasoning : STR(""), context, {cuts[0], cuts[1] - cuts[0]},
                      context, {cuts[1], cuts[2] - cuts[1]}, {cuts[2], cuts[3] - cuts[2]}};
  if (assistant && length(calls)) {
    if (length(frames)) return {STR("Muse omits the content of an assistant turn containing tool calls; put its media in a separate turn"), STR(""), -1};
    content = calls;
  }
  if (!video_budget) return render<false>(framing, content, parts, frames, part_count, image_budget, 0);
  return render<true>(framing, content, parts, frames, part_count, image_budget, video_budget);
}
}  // namespace muse::chat
