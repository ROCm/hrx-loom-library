// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>

namespace weights {
using Bytes = loom::type::buffer<const unsigned char>;

// A transpose reads the physical rows as output columns. The reversed form
// visits those rows last-to-first, as used for convolution taps.
enum class Order { contiguous, transpose, reverse_transpose };

namespace detail {
[[loom::symbol("weights.prepare_bf16")]]
long long prepare_bf16(Bytes key, loom::type::buffer<const int> extents,
                       int rank, int count, Order order);
}  // namespace detail

// Called by a weight policy for one SafeTensors entry in its source scope.
// The extents describe the file tensor, before any transpose.
template <Order order, int... Extents>
inline long long widen_bf16(Bytes key) {
  static_assert(sizeof...(Extents) > 0 && ((Extents > 0) && ...));
  static_assert(order == Order::contiguous || sizeof...(Extents) == 2);
  constexpr long long count = (1LL * ... * Extents);
  static_assert(count <= __INT_MAX__);
  const int extents[] = {Extents...};
  return detail::prepare_bf16(key, loom::buffer::root(extents),
                              sizeof...(Extents), count, order);
}
}  // namespace weights
