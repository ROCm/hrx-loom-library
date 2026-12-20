// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once

#include "playback.h"
#include <loomcxx/buffer.h>
#include <loomcxx/view.h>

namespace audio::playback {
using Bytes = loom::type::buffer<unsigned char>;
using Read = loom::type::buffer<const unsigned char>;

template <typename T, typename B>
[[loom::inline]] T read(B buffer, unsigned at) {
  return loom::buffer::view<1>(loom::buffer::cast<const T>(buffer), loom::type::offset{at}, {})[0];
}
template <typename T>
[[loom::inline]] void write(Bytes buffer, unsigned at, T value) {
  loom::buffer::view<1>(loom::buffer::cast<T>(buffer), loom::type::offset{at}, {})[0] = value;
}

[[loom::symbol("audio.playback.plan512")]]
unsigned plan512(Bytes packet, unsigned at, Size history, unsigned source, unsigned capacity, unsigned live,
                 unsigned destination, Size input, unsigned rate, bool final);
[[loom::symbol("audio.playback.plan256")]]
unsigned plan256(Bytes packet, unsigned at, Size history, unsigned source, unsigned capacity, unsigned live,
                 unsigned destination, Size input, unsigned rate, bool final, unsigned prefix_bytes);
}  // namespace audio::playback
