// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/meta-models/Muse-Glimmer-30B/program/chat_media.h"
#include "model/meta-models/Muse-Glimmer-30B/program/vision_geometry.h"

namespace muse::chat {
using namespace text::json;
#define STR(value) loom::buffer::root(loom::buffer::constant(value))

namespace {
// Fill a run of the publisher's nine-byte marker with disjoint bulk copies.
// Even the full 4096-row grid needs at most twelve copies after its seed.
void patches(Writer& out, unsigned rows) {
  Bytes patch = STR("<|patch|>");
  Size total = rows * length(patch);
  out.reserve(total);
  Size begin = out.used;
  out.append(patch);
  for (Size written = length(patch); written < total;) {
    Size chunk = written < total - written ? written : total - written;
    loom::buffer::copy(out.output, at(begin), out.output, at(begin + written), at(chunk));
    written += chunk;
  }
  out.used = begin + total;
}
}  // namespace

Fragment media(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned budget) {
  Size count = length(frames) / 16;
  const unsigned frame_count = unsigned(count);
  Size directory_bytes = count * 28;
  Storage directory = storage(directory_bytes);
  Writer out = writer(length(prefix) + length(content) + length(suffix));
  out.append(prefix);
  for (Size i = 0; i < part_count; ++i) {
    auto part = loom::buffer::view<6>(loom::buffer::cast<const unsigned>(parts), at(i * 24), {});
    if (part[0] == 0) {
      out.append(content, {part[1], part[2]});
    } else {
      if (part[0] != 1) return {STR(""), STR(""), -1};
      unsigned first = part[3];
      // Native inspection gives each ordered still exactly one frame.
      // Its message-local frame ordinal is also its projection ordinal.
      loom::assume(first < frame_count);
      auto frame = loom::buffer::view<2>(loom::buffer::cast<const unsigned>(frames), at(Size(first) * 16), {});
      auto grid = vision::image_grid(frame[0], frame[1], budget);
      unsigned rows = grid.columns * grid.rows;
      out.append(STR("<|image_start|>"));
      Size begin = out.used;
      patches(out, rows);
      auto marker = loom::buffer::view<7>(loom::buffer::cast<unsigned>(directory), at(Size(first) * 28), {});
      marker[0] = first;
      marker[1] = 1;
      marker[2] = unsigned(begin);
      marker[3] = unsigned(out.used - begin);
      marker[4] = rows;
      marker[5] = unsigned(directory_bytes);
      marker[6] = 0;
      out.append(STR("<|image_end|>"));
    }
  }
  out.append(suffix);
  return {out.finish(), read_only(directory), count};
}
}  // namespace muse::chat
