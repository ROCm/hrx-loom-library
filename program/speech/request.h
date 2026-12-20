// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/object.h>
#include <loomcxx/view.h>

namespace speech {

// The service lends the selection until preparation returns. Each buffer holds
// one model-defined registration in request order, or an ID for a built-in voice.
struct [[loom::import("vm", "buffer")]] VoiceState;
using Voices = loom::type::view<loom::type::shape<loom::type::dynamic>, loom::type::ref<VoiceState>>;

[[loom::import("input", "buffer_at")]]
loom::type::buffer<const unsigned char> voice(loom::type::index ordinal, [[loom::access("read")]] Voices voices);

struct PreparedRequest {
  // Canonical request state passed to subsequent scheduling callbacks.
  loom::type::buffer<unsigned char> state;
  // Host input lent to work preparation, also uploaded for a fixed input row.
  loom::type::buffer<const unsigned char> payload;
  // Request-local entry whose optional checkpoint can seed this row, or -1.
  long long checkpoint_voice;
  // Total variable bytes to back at admission, across all state planes.
  unsigned long long state_length;
};

}  // namespace speech
