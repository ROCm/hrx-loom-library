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
  // Optional device input submitted at admission.
  loom::type::buffer<const unsigned char> payload;
  // Request-local entry whose optional checkpoint can seed this row, or -1.
  long long checkpoint_voice;
};

struct ContextRequest {
  // Model-owned host state for the lifetime of the synthesis.
  loom::type::buffer<unsigned char> state;
  // Device input submitted on admission.
  loom::type::buffer<const unsigned char> payload;
  // Optional source speaker checkpoint ordinal, or -1.
  long long checkpoint_voice;
  // Mutable device bytes needed for this input and its output allowance.
  unsigned long long state_length;
};

}  // namespace speech
