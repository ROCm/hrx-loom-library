// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once

namespace audio::playback {

// Q25 represents every binary32 rate in the service interval [1/4, 4].
constexpr unsigned unity = 1u << 25;
inline unsigned rate(float speed) { return unsigned(speed * float(unity)); }

using Size = unsigned long long;

// Native PCM16 samples and their tile status words, excluding model metadata.
[[loom::symbol("audio.pcm16.row_bytes")]] Size native_row_bytes(Size capacity);

constexpr Size duration(Size input, unsigned rate) {
  return input / rate * unity + (input % rate * unity + rate / 2) / rate;
}

// Publication reserves enough source for every candidate and its successor.
// This makes the selected waveform independent of how producers cut blocks.
template <unsigned Hop>
constexpr Size ready(Size input, unsigned rate) {
  if (rate == unity) return input;
  Size target = duration(input, rate);
  if (input < 2 * Hop || target < Hop) return 0;
  if (input < 3 * Hop || target < 3 * Hop) return Hop;
  Size by_input = ((input - 3 * Hop) / rate) * (unity / Hop) +
                  ((input - 3 * Hop) % rate) * (unity / Hop) / rate;
  Size by_output = target / Hop - 2;
  return Hop * (1 + (by_input < by_output ? by_input : by_output));
}

template <unsigned Hop>
constexpr unsigned history_samples = 16 * Hop;
template <unsigned Hop>
constexpr unsigned history_bytes = 64 + history_samples<Hop> * sizeof(short);

// Packet consumed by a single workgroup. Origins are byte offsets in the
// resident state and feedback buffers. The published range is contiguous.
struct alignas(8) Row {
  // Resident storage for the previous match and circular suffix of native PCM.
  Size history;
  // First native PCM sample in the feedback buffer.
  unsigned source;
  // Capacity of the native row before its per-tile nonfinite flags.
  unsigned capacity;
  // Native samples accepted from this block, excluding decoder padding.
  unsigned live;
  // Feedback byte offset of the status word, followed by the new PCM.
  unsigned destination;
  // Exact number of playback samples to publish.
  unsigned count;
  // Source frames advanced per playback frame, in Q25.
  unsigned rate;
  // Number of earlier samples available in the ring.
  unsigned retained;
  // Ring position of the first sample in this block.
  unsigned head;
  // Expected first analysis position, relative to source, in Q25 / Hop units.
  int phase;
  // True when the stream has never emitted a hop.
  unsigned first;
  // True when all remaining samples, including a partial hop, may be emitted.
  unsigned final;
  // Bytes of producer metadata immediately preceding the native PCM. Those
  // bytes travel immediately before the playback status in the result.
  unsigned prefix_bytes;
};
static_assert(sizeof(Row) == 56);

constexpr unsigned packet_bytes(unsigned count) { return 4 + ((2 * count + 3) & ~3u); }

// Even a final empty block can publish retained audio. At the minimum rate
// three hops of analysis lookahead occupy twelve hops of playback.
template <unsigned Hop>
constexpr unsigned max_count(unsigned source_capacity) { return 4 * source_capacity + 16 * Hop; }

}  // namespace audio::playback
