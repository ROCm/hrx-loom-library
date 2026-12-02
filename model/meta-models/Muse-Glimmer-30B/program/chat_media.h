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

// Prefix and suffix come from the chat template. Parts address the decoded
// content and native display-frame directory for this message. A zero video
// budget selects a registration that accepts only still images.
[[loom::symbol("muse.chat.media")]] Fragment media(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned image_budget, unsigned video_budget);
}  // namespace muse::chat
