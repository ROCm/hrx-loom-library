// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/text/request_writer.h"

namespace muse::chat {
using text::json::Bytes;
using text::json::Size;

struct Fragment {
  // Complete message bytes, or the diagnostic if a clip cannot be projected.
  Bytes text;
  // Native projection records and their resize dimensions in message order.
  Bytes projections;
  // Number of projections, or -1 for an unsupported clip.
  Size count;
};

// A still-only registration has no video timestamp formatter in its VM closure.
[[loom::symbol("muse.chat.stills")]] Fragment stills(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned budget);

// The request plan starts with four byte offsets per message. They delimit
// the prefix, optional default reasoning line, and suffix in the same buffer.
// Native message content and decoded frames are supplied separately.
constexpr Size message_record_bytes = 4 * sizeof(Size);
template <typename Word>
[[loom::inline]] static auto message_bounds(loom::type::buffer<Word> storage, Size ordinal) {
  return loom::buffer::view<4>(storage, text::json::at(ordinal * message_record_bytes), {});
}

[[loom::symbol("muse.chat.message")]] Fragment message(Bytes context, Size ordinal, Bytes content, Bytes parts, Bytes frames, Size part_count, Bytes reasoning, Bytes calls, Bytes role, unsigned image_budget, unsigned video_budget);
}  // namespace muse::chat
