// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace text::output {
using Bytes = loom::type::buffer<const unsigned char>;
using Size = long long;

struct Span {
  // Destination channel, or zero for hidden framing.
  Size kind;
  // First byte to publish in the cumulative response.
  Size begin;
  // Next cursor. An unchanged cursor keeps the suffix for a later call.
  Size end;
  // Model state at that cursor.
  Size state;
};

struct Control {
  // First byte of the token spelling in the supplied text.
  Size begin;
  // Exclusive end of the spelling.
  Size end;
  // ID from the model's tokenizer.
  Size id;
};

// The service retires consumed controls between calls. Streaming sees the
// entire response. Tool parsing sees only its unconsumed suffix.
struct Controls {
  // Borrowed (begin, end, token ID) triples in generation order.
  Bytes records;
  // Absolute response offset of the first byte in the supplied text.
  Size origin;

  [[loom::inline]] Size count() const {
    return loom::offset::cast<Size>(loom::buffer::length(records)) /
           static_cast<Size>(3 * sizeof(Size));
  }

  [[loom::inline]] Control operator[](Size index) const {
    const Size position = index * static_cast<Size>(3 * sizeof(Size));
    loom::assume(position >= 0);
    auto row = loom::buffer::view<3>(loom::buffer::cast<const Size>(records),
                                     loom::offset::cast(position), {});
    return {row[0] - origin, row[1] - origin, row[2]};
  }
};
}  // namespace text::output
