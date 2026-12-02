// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/text/request_writer.h"

namespace muse::chat {
using text::json::Bytes;
using text::json::Size;

struct Fragment {
  // Complete message bytes, including role framing.
  Bytes text;
  // One native projection record per image in message order.
  Bytes projections;
  // Number of records, or -1 when a video requires temporal projection.
  Size count;
};

// Prefix and suffix come from the chat template. Parts address the decoded
// content and native display-frame directory for this message.
[[loom::symbol("muse.chat.media")]] Fragment media(Bytes prefix, Bytes content, Bytes parts, Bytes frames, Bytes suffix, Size part_count, unsigned budget);
}  // namespace muse::chat
