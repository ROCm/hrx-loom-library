// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/meta-models/Muse-Glimmer-30B/program/chat_media.h"
#include "model/meta-models/Muse-Glimmer-30B/program/vision_geometry.h"

namespace muse::chat {
using namespace text::json;
#define STR(value) loom::buffer::root(loom::buffer::constant(value))

[[loom::import("json", "format_f64")]] Bytes format_time(double value, int fractional_digits);

namespace {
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
Fragment render(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned image_budget, unsigned video_budget) {
  // Every still and every successive pair of video frames owns one record.
  // An odd final frame gets a one-plane record and the repeated-frame filter.
  const unsigned frame_count = unsigned(length(frames) / 16);
  unsigned groups = frame_count;
  if constexpr (with_video) {
    for (Size i = 0; i < part_count; ++i) {
      auto part = loom::buffer::view<6>(loom::buffer::cast<const unsigned>(parts), at(i * 24), {});
      groups -= part[4] / 2;
    }
  }
  Size metadata = Size(groups) * 28;
  Storage directory = storage(metadata + groups * 8);
  Writer out = writer(length(prefix) + length(content) + length(suffix));
  out.append(prefix);
  unsigned group = 0;
  for (Size i = 0; i < part_count; ++i) {
    auto part = loom::buffer::view<6>(loom::buffer::cast<const unsigned>(parts), at(i * 24), {});
    if (part[0] == 0) {
      out.append(content, {part[1], part[2]});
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
  out.append(suffix);
  return {out.finish(), read_only(directory), groups};
}
}  // namespace

Fragment stills(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned budget) {
  return render<false>(prefix, content, parts, frames, suffix, part_count, budget, 0);
}

Fragment media(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned image_budget, unsigned video_budget) {
  if (!video_budget) return stills(prefix, content, parts, frames, suffix, part_count, image_budget);
  return render<true>(prefix, content, parts, frames, suffix, part_count, image_budget, video_budget);
}
}  // namespace muse::chat
