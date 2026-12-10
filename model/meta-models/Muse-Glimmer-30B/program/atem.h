// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/text/request_writer.h"

namespace muse {
using text::json::Bytes;
struct ToolDefinitions {
  // Instructions and schemas appended to the system message.
  Bytes definitions;
  // Ordered legal recipients, including the analysis and user channels.
  Bytes recipients;
};

[[loom::symbol("muse.atem.definitions")]] ToolDefinitions tool_definitions(Bytes schemas, Bytes descriptions);
[[loom::symbol("muse.atem.call")]] Bytes render_call(Bytes name, Bytes args, long long ordinal);
}  // namespace muse
