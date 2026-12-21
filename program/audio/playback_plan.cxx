// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "playback_plan.h"

namespace audio::playback {

// The VM chooses the exact feedback transfer before submitting device work.
// Only the circular waveform and previous selected lag live on the device.
template <unsigned Hop>
unsigned plan(Bytes packet, unsigned at, Size history, unsigned source, unsigned capacity, unsigned live,
              unsigned destination, Size input, unsigned rate, bool final, unsigned prefix_bytes) {
  Size played = ready<Hop>(input, rate);
  Size end = final ? duration(input + live, rate) : ready<Hop>(input + live, rate);
  unsigned count = unsigned(end - played);
  constexpr unsigned scale = unity / Hop;
  // Difference in modular arithmetic gives a small signed block-local phase
  // even after a long stream. Each additional output hop adds exactly rate.
  unsigned phase = unsigned(played / Hop) * rate - unsigned(input) * scale + scale / 2;
  write<Size>(packet, at + __builtin_offsetof(Row, history), history);
  write<unsigned>(packet, at + __builtin_offsetof(Row, source), source);
  write<unsigned>(packet, at + __builtin_offsetof(Row, capacity), capacity);
  write<unsigned>(packet, at + __builtin_offsetof(Row, live), live);
  write<unsigned>(packet, at + __builtin_offsetof(Row, destination), destination + prefix_bytes);
  write<unsigned>(packet, at + __builtin_offsetof(Row, count), count);
  write<unsigned>(packet, at + __builtin_offsetof(Row, rate), rate);
  write<unsigned>(packet, at + __builtin_offsetof(Row, retained), input < history_samples<Hop> ? unsigned(input) : history_samples<Hop>);
  write<unsigned>(packet, at + __builtin_offsetof(Row, head), unsigned(input) & (history_samples<Hop> - 1));
  write<unsigned>(packet, at + __builtin_offsetof(Row, phase), phase);
  write<unsigned>(packet, at + __builtin_offsetof(Row, first), !played);
  write<unsigned>(packet, at + __builtin_offsetof(Row, final), final);
  write<unsigned>(packet, at + __builtin_offsetof(Row, prefix_bytes), prefix_bytes);
  return prefix_bytes + packet_bytes(count);
}

// Loom producers and C++ producers share the same byte layout and clock.
unsigned plan512(Bytes packet, unsigned at, Size history, unsigned source, unsigned capacity, unsigned live,
                 unsigned destination, Size input, unsigned rate, bool final) {
  return plan<512>(packet, at, history, source, capacity, live, destination, input, rate, final, 0);
}
unsigned plan256(Bytes packet, unsigned at, Size history, unsigned source, unsigned capacity, unsigned live,
                 unsigned destination, Size input, unsigned rate, bool final, unsigned prefix_bytes) {
  return plan<256>(packet, at, history, source, capacity, live, destination, input, rate, final, prefix_bytes);
}

}  // namespace audio::playback
