// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "playback.h"
#include <loomcxx/kernel.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>

namespace {
namespace k = loom::kernel;
namespace playback = audio::playback;
// One workgroup owns the history and analysis clock for one stream. The
// cooperative match exchanges scores within logical groups of 32 workers.
static LOOM_INLINE unsigned worker_count(unsigned hop) {
  return loom::target::subgroup::size() >= 32u ? hop : 1u;
}
static k::configuration grid512(unsigned rows) { return {{rows, 1, 1}, {worker_count(512), 1, 1}}; }
static k::configuration grid256(unsigned rows) { return {{rows, 1, 1}, {worker_count(256), 1, 1}}; }
unsigned distance(unsigned a, unsigned b) { return a > b ? a - b : b - a; }
bool better(float a, unsigned i, float b, unsigned j, unsigned center) {
  unsigned di = distance(i, center), dj = distance(j, center);
  return a > b || (a == b && (di < dj || (di == dj && i < j)));
}
float correlation(float dot, float energy) {
  return dot * (dot >= 0.f ? dot : -dot) / (energy + 1.e-18f);
}
unsigned refine_lag(unsigned coarse, unsigned slot, unsigned width) {
  unsigned lag = coarse + slot >= 3 ? coarse + slot - 3 : 0;
  return lag < width ? lag : width;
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

template <unsigned Hop>
LOOM_INLINE float coarse_score(const float* reference, const float* candidates) {
  float dot = 0.f, energy = 0.f;
  [[loom::unroll(8)]] for (unsigned i = 0; i < Hop / 4; ++i) {
    float v = candidates[i];
    dot += v * reference[i]; energy += v * v;
  }
  return correlation(dot, energy);
}

// Each workgroup follows a single stream. Successive hops need the preceding
// match. Within a hop, lanes score independent candidate lags, first at
// quarter resolution, then at full resolution around the best coarse lag.
template <unsigned Hop>
LOOM_INLINE unsigned match_cooperative(unsigned lane, unsigned width, unsigned center, float* reference, float* candidates,
                                       float* reduced_ref, float* reduced, float* scores, unsigned* winners) {
  float best = -1.e30f;
  unsigned chosen = center;
  for (unsigned j = lane; j <= width / 4; j += Hop) {
    float score = coarse_score<Hop>(reduced_ref, reduced + j);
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
  unsigned j = refine_lag(coarse, slot, width);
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
      unsigned lag = refine_lag(coarse, c, width);
      float score = correlation(scores[c], reduced[c]);
      if (better(score, lag, best, chosen, center)) { best = score; chosen = lag; }
    }
    winners[0] = chosen;
  }
  k::workgroup::barrier();
  return winners[0];
}

using F32x4 = float __attribute__((ext_vector_type(4)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using F32x16 = float __attribute__((ext_vector_type(16)));

// Sum the same sixteen partial products in the same order as the cooperative
// XOR reduction. Adjacent candidate scores can differ by only a few ulps.
LOOM_INLINE float sum_parts(F32x16 values) {
  F32x8 eight = loom::vector::slice<F32x8>(values, 0) + loom::vector::slice<F32x8>(values, 8);
  F32x4 four = loom::vector::slice<F32x4>(eight, 0) + loom::vector::slice<F32x4>(eight, 4);
  return (four[0] + four[2]) + (four[1] + four[3]);
}

template <unsigned Hop>
LOOM_INLINE unsigned match_single(unsigned width, unsigned center, float* reference, float* candidates,
                                  float* reduced_ref, float* reduced) {
  // Cropping the center ± Hop search interval can only shorten it.
  loom::assume(width <= 2 * Hop);
  float best = -1.e30f;
  unsigned chosen = center;
  unsigned count = width / 4 + 1, groups = count / 4;
  auto coarse_view = loom::buffer::view<3 * Hop / 4>(reduced, {});
  // A vector lane follows one lag, keeping the coarse accumulation ordered.
  for (unsigned group = 0; group < groups; ++group) {
    unsigned j = 4 * group;
    F32x4 dot{}, energy{};
    for (unsigned i = 0; i < Hop / 4; ++i) {
      F32x4 v = loom::vector::load<F32x4>(coarse_view, {j + i});
      dot += v * reduced_ref[i];
      energy += v * v;
    }
    [[loom::unroll]] for (unsigned lane = 0; lane < 4; ++lane) {
      float score = correlation(dot[lane], energy[lane]);
      unsigned lag = 4 * (j + lane);
      if (better(score, lag, best, chosen, center)) { best = score; chosen = lag; }
    }
  }
  for (unsigned j = 4 * groups; j < count; ++j) {
    float score = coarse_score<Hop>(reduced_ref, reduced + j);
    if (better(score, 4 * j, best, chosen, center)) { best = score; chosen = 4 * j; }
  }
  unsigned coarse = chosen;
  best = -1.e30f;
  auto ref_view = loom::buffer::view<Hop>(reference, {});
  auto candidates_view = loom::buffer::view<3 * Hop>(candidates, {});
  for (unsigned slot = 0; slot < 7; ++slot) {
    unsigned lag = refine_lag(coarse, slot, width);
    F32x16 dot{}, energy{};
    for (unsigned at = 0; at < Hop; at += 16) {
      F32x16 v = loom::vector::load<F32x16>(candidates_view, {lag + at});
      F32x16 r = loom::vector::load<F32x16>(ref_view, {at});
      dot += v * r; energy += v * v;
    }
    float score = correlation(sum_parts(dot), sum_parts(energy));
    if (better(score, lag, best, chosen, center)) { best = score; chosen = lag; }
  }
  return chosen;
}

template <unsigned Hop, bool Cooperative>
LOOM_INLINE void render(unsigned lane, const playback::Row* stream_row, unsigned char* state, unsigned char* packet) {
  const auto& row = *stream_row;
  constexpr unsigned workers = Cooperative ? Hop : 1;
  constexpr auto space = Cooperative ? loom::memory_space::workgroup : loom::memory_space::private_;
  float* reference = loom::buffer::alloca<float, space>(Hop);
  float* candidates = loom::buffer::alloca<float, space>(3 * Hop);
  float* reduced_ref = loom::buffer::alloca<float, space>(Hop / 4);
  float* reduced = loom::buffer::alloca<float, space>(3 * Hop / 4);
  float* scores = loom::buffer::alloca<float, space>(Hop / 32);
  unsigned* winners = loom::buffer::alloca<unsigned, space>(Hop / 32);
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
    for (unsigned i = lane; i < row.count; i += workers) output[i] = native[i];
    return;
  }
  int* previous = reinterpret_cast<int*>(state + row.history);
  short* ring = reinterpret_cast<short*>(state + row.history + 64);
  int begin = -int(row.retained), last = int(row.live) - 1;
  int prev = row.first ? begin : *previous;
  unsigned written = 0, phase = unsigned(row.phase);
  if (row.first && row.count) {
    unsigned n = row.count < Hop ? row.count : Hop;
    for (unsigned i = lane; i < n; i += workers)
      output[i] = sample<Hop>(native, ring, row.head, begin, last, prev + int(i));
    written = n;
    phase += row.rate;
  }
  while (written < row.count) {
    unsigned left = row.count - written;
    if (row.final && left <= Hop) {
      // Land on the last native sample, including streams shorter than a hop.
      for (unsigned i = lane; i < left; i += workers) {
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
    for (unsigned group = lane; group < 3 * Hop / 4; group += workers) {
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
    unsigned lag;
    if constexpr (Cooperative) {
      k::workgroup::barrier();
      lag = match_cooperative<Hop>(lane, width, nearest, reference, candidates, reduced_ref, reduced, scores, winners);
    } else {
      lag = match_single<Hop>(width, nearest, reference, candidates, reduced_ref, reduced);
    }
    for (unsigned i = lane; i < Hop; i += workers)
      output[written + i] = blend(reference[i], candidates[lag + i], i, Hop);
    prev = low + int(lag);
    written += Hop;
    phase += row.rate;
    if constexpr (Cooperative) k::workgroup::barrier();
  }
  // All lanes finish reading the old ring before any lane overwrites it.
  if constexpr (Cooperative) k::workgroup::barrier();
  constexpr unsigned retained = playback::history_samples<Hop>;
  unsigned keep = row.live < retained ? row.live : retained;
  for (unsigned i = lane; i < keep; i += workers) {
    unsigned at = row.live - keep + i;
    ring[(row.head + at) & (retained - 1)] = native[at];
  }
  if (!lane) *previous = prev - int(row.live);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("audio.playback.render")
void render_row(unsigned hop, unsigned workers, unsigned lane, const playback::Row* row, unsigned char* state, unsigned char* packet);

LOOM_TEMPLATE_DEF(render_row)
void render_single(unsigned hop, unsigned workers, unsigned lane, const playback::Row* row, unsigned char* state, unsigned char* packet)
    [[loom::where(workers == 1u)]] {
  if (hop == 512) render<512, false>(0, row, state, packet);
  else render<256, false>(0, row, state, packet);
}

LOOM_TEMPLATE_DEF(render_row)
void render_cooperative(unsigned hop, unsigned workers, unsigned lane, const playback::Row* row, unsigned char* state, unsigned char* packet)
    [[loom::where(workers > 1u && workers == hop)]] {
  if (hop == 512) render<512, true>(lane, row, state, packet);
  else render<256, true>(lane, row, state, packet);
}

template <unsigned Hop>
LOOM_INLINE void stream(const unsigned char* work, unsigned row_origin, unsigned char* state, unsigned char* output) {
  auto rows = reinterpret_cast<const playback::Row*>(work + row_origin);
  render_row(Hop, k::workgroup::size.x, k::workitem::id.x, rows + k::workgroup::id.x, state, output);
}
}  // namespace

extern "C" [[loom::kernel(grid512)]] void audio_playback_512(const unsigned char* work, unsigned row_origin, unsigned char* state, unsigned char* output) {
  stream<512>(work, row_origin, state, output);
}
extern "C" [[loom::kernel(grid256)]] void audio_playback_256(const unsigned char* work, unsigned row_origin, unsigned char* state, unsigned char* output) {
  stream<256>(work, row_origin, state, output);
}
