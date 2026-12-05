// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "playback.h"
#include <loomcxx/kernel.h>

namespace {
namespace k = loom::kernel;
namespace playback = audio::playback;
static k::configuration grid512(unsigned rows) { return {{rows, 1, 1}, {512, 1, 1}}; }
static k::configuration grid256(unsigned rows) { return {{rows, 1, 1}, {256, 1, 1}}; }
unsigned distance(unsigned a, unsigned b) { return a > b ? a - b : b - a; }
bool better(float a, unsigned i, float b, unsigned j, unsigned center) {
  unsigned di = distance(i, center), dj = distance(j, center);
  return a > b || (a == b && (di < dj || (di == dj && i < j)));
}
short blend(float a, float b, unsigned i, unsigned count) {
  float t = count > 1 ? float(i) / float(count - 1) : 1.f;
  float sample = a + (b - a) * (t * t * (3.f - 2.f * t));
  return short(int(sample + (sample < 0.f ? -.5f : .5f)));
}
template <unsigned Hop>
[[loom::inline]] short sample(const short* native, const short* ring, unsigned head, int low, int high, int i) {
  i = i < low ? low : i > high ? high : i;
  return i < 0 ? ring[(head + unsigned(i)) & (playback::history_samples<Hop> - 1)] : native[i];
}

// Each workgroup follows a single stream. Successive hops need the preceding
// match. Within a hop, lanes score independent candidate lags, first at
// quarter resolution, then at full resolution around the best coarse lag.
template <unsigned Hop>
[[loom::inline]] unsigned match(unsigned lane, unsigned width, unsigned center, float* reference, float* candidates,
                                float* reduced_ref, float* reduced, float* scores, unsigned* winners) {
  float best = -1.e30f;
  unsigned chosen = center;
  for (unsigned j = lane; j <= width / 4; j += Hop) {
    float dot = 0.f, energy = 0.f;
    [[loom::unroll(8)]] for (unsigned i = 0; i < Hop / 4; ++i) {
      float v = reduced[j + i];
      dot += v * reduced_ref[i];
      energy += v * v;
    }
    float score = dot * (dot >= 0.f ? dot : -dot) / (energy + 1.e-18f);
    if (better(score, j * 4, best, chosen, center)) { best = score; chosen = j * 4; }
  }
  constexpr unsigned waves = Hop / 32;
  [[loom::unroll]] for (unsigned step = 0; step < 5; ++step) {
    float other = k::subgroup::shuffle_xor(best, 1u << step, 32).value;
    unsigned j = k::subgroup::shuffle_xor(chosen, 1u << step, 32).value;
    if (better(other, j, best, chosen, center)) { best = other; chosen = j; }
  }
  if (lane % 32 == 0) { scores[lane / 32] = best; winners[lane / 32] = chosen; }
  k::workgroup::barrier();
  if (lane < waves) {
    best = scores[lane]; chosen = winners[lane];
    for (unsigned d = waves / 2; d; d >>= 1) {
      float other = k::subgroup::shuffle_xor(best, d, waves).value;
      unsigned j = k::subgroup::shuffle_xor(chosen, d, waves).value;
      if (better(other, j, best, chosen, center)) { best = other; chosen = j; }
    }
    if (!lane) winners[0] = chosen;
  }
  k::workgroup::barrier();
  unsigned coarse = winners[0], slot = lane / 16, part = lane % 16;
  unsigned j = coarse + slot >= 3 ? coarse + slot - 3 : 0;
  if (j > width) j = width;
  float dot = 0.f, energy = 0.f;
  if (slot < 7) {
    [[loom::unroll(8)]] for (unsigned i = 0; i < Hop / 16; ++i) {
      unsigned at = part + 16 * i;
      float v = candidates[j + at]; dot += v * reference[at]; energy += v * v;
    }
  }
  for (unsigned d = 8; d; d >>= 1) {
    dot += k::subgroup::shuffle_xor(dot, d, 16).value;
    energy += k::subgroup::shuffle_xor(energy, d, 16).value;
  }
  if (slot < 7 && !part) { scores[slot] = dot; reduced[slot] = energy; }
  k::workgroup::barrier();
  if (!lane) {
    best = -1.e30f; chosen = coarse;
    for (unsigned c = 0; c < 7; ++c) {
      unsigned lag = coarse + c >= 3 ? coarse + c - 3 : 0;
      if (lag > width) lag = width;
      dot = scores[c];
      float score = dot * (dot >= 0.f ? dot : -dot) / (reduced[c] + 1.e-18f);
      if (better(score, lag, best, chosen, center)) { best = score; chosen = lag; }
    }
    winners[0] = chosen;
  }
  k::workgroup::barrier();
  return winners[0];
}

template <unsigned Hop>
[[loom::inline]] void render(const playback::Row* rows, unsigned char* state, unsigned char* packet,
                             float* reference, float* candidates, float* reduced_ref, float* reduced,
                             float* scores, unsigned* winners) {
  const auto& row = rows[k::workgroup::id.x];
  unsigned lane = k::workitem::id.x;
  const short* native = reinterpret_cast<const short*>(packet + row.source);
  unsigned* status = reinterpret_cast<unsigned*>(packet + row.destination);
  short* output = reinterpret_cast<short*>(packet + row.destination + 4);
  if (!lane) {
    const auto* flags = reinterpret_cast<const unsigned short*>(native + row.capacity);
    unsigned failed = 0;
    for (unsigned at = 0; at < row.live; at += 64) {
      unsigned remaining = row.live - at;
      failed |= unsigned(flags[at / 64] > (remaining < 64 ? 64 - remaining : 0));
    }
    *status = failed;
    for (unsigned i = 0; i < row.prefix_bytes; ++i)
      packet[row.destination - row.prefix_bytes + i] = packet[row.source - row.prefix_bytes + i];
  }
  if (row.rate == playback::unity) {
    for (unsigned i = lane; i < row.count; i += Hop) output[i] = native[i];
    return;
  }
  int* previous = reinterpret_cast<int*>(state + row.history);
  short* ring = reinterpret_cast<short*>(state + row.history + 64);
  int begin = -int(row.retained), last = int(row.live) - 1;
  int prev = row.first ? begin : *previous;
  unsigned written = 0, phase = unsigned(row.phase);
  if (row.first && row.count) {
    unsigned n = row.count < Hop ? row.count : Hop;
    for (unsigned i = lane; i < n; i += Hop)
      output[i] = sample<Hop>(native, ring, row.head, begin, last, prev + int(i));
    written = n;
    phase += row.rate;
  }
  while (written < row.count) {
    unsigned left = row.count - written;
    if (row.final && left <= Hop) {
      // Land on the last native sample, including streams shorter than a hop.
      for (unsigned i = lane; i < left; i += Hop) {
        float a = sample<Hop>(native, ring, row.head, begin, last, prev + int(Hop + i));
        float b = sample<Hop>(native, ring, row.head, begin, last, int(row.live) - int(left) + int(i));
        output[written + i] = blend(a, b, i, left);
      }
      break;
    }
    constexpr unsigned shift = Hop == 512 ? 16 : 17;
    int center = int(phase) >> shift;
    int low = center - int(Hop), high = center + int(Hop);
    int latest = int(row.live) - int(2 * Hop);
    if (high > latest) high = latest;
    if (high < begin) high = begin;
    if (low > high) low = high;
    if (low < begin) low = begin;
    unsigned width = unsigned(high - low);
    unsigned nearest = center < low ? 0 : center > high ? width : unsigned(center - low);
    for (unsigned group = lane; group < 3 * Hop / 4; group += Hop) {
      unsigned at = group * 4;
      float sum = 0.f;
      [[loom::unroll]] for (unsigned j = 0; j < 4; ++j) {
        float v = sample<Hop>(native, ring, row.head, begin, last, low + int(at + j));
        candidates[at + j] = v; sum += v;
      }
      reduced[group] = sum;
      if (group < Hop / 4) {
        sum = 0.f;
        [[loom::unroll]] for (unsigned j = 0; j < 4; ++j) {
          float v = sample<Hop>(native, ring, row.head, begin, last, prev + int(Hop + at + j));
          reference[at + j] = v; sum += v;
        }
        reduced_ref[group] = sum;
      }
    }
    k::workgroup::barrier();
    unsigned lag = match<Hop>(lane, width, nearest, reference, candidates, reduced_ref, reduced, scores, winners);
    for (unsigned i = lane; i < Hop; i += Hop)
      output[written + i] = blend(reference[i], candidates[lag + i], i, Hop);
    prev = low + int(lag);
    written += Hop;
    phase += row.rate;
    k::workgroup::barrier();
  }
  // All lanes finish reading the old ring before any lane overwrites it.
  k::workgroup::barrier();
  constexpr unsigned retained = playback::history_samples<Hop>;
  unsigned keep = row.live < retained ? row.live : retained;
  for (unsigned i = lane; i < keep; i += Hop) {
    unsigned at = row.live - keep + i;
    ring[(row.head + at) & (retained - 1)] = native[at];
  }
  if (!lane) *previous = prev - int(row.live);
}
}  // namespace

extern "C" [[loom::kernel(grid512)]] void audio_playback_512(const unsigned char* work, unsigned row_origin, unsigned char* state, unsigned char* output) {
  auto rows = reinterpret_cast<const playback::Row*>(work + row_origin);
  constexpr unsigned H = 512;
  LOOM_WORKGROUP float reference[H], candidates[3 * H], reduced_ref[H / 4], reduced[3 * H / 4], scores[16];
  LOOM_WORKGROUP unsigned winners[16];
  render<H>(rows, state, output, reference, candidates, reduced_ref, reduced, scores, winners);
}
extern "C" [[loom::kernel(grid256)]] void audio_playback_256(const unsigned char* work, unsigned row_origin, unsigned char* state, unsigned char* output) {
  auto rows = reinterpret_cast<const playback::Row*>(work + row_origin);
  constexpr unsigned H = 256;
  LOOM_WORKGROUP float reference[H], candidates[3 * H], reduced_ref[H / 4], reduced[3 * H / 4], scores[16];
  LOOM_WORKGROUP unsigned winners[16];
  render<H>(rows, state, output, reference, candidates, reduced_ref, reduced, scores, winners);
}
