// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/check.h>

using Bytes = loom::type::buffer<const unsigned char>;
using Offset = loom::type::offset;
using Size = long long;
struct Span {
  Size kind;
  Size begin;
  Size end;
  Size state;
};
[[loom::symbol("text_output_next_v2")]] Span next(Bytes response, Size previous, Size state, int phase);
#define TEXT(value) loom::buffer::root(loom::buffer::constant(value))

static bool splits(Bytes marker, Size from, Size to) {
  const Offset length = loom::buffer::length(marker);
  for (Offset n{1}; n < length; n = n + Offset{1}) {
    auto prefix = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_>(n));
    loom::buffer::copy(marker, Offset{0}, prefix, Offset{0}, n);
    Span held = next(loom::buffer::cast<const unsigned char>(prefix), 0, from, 0);
    if (held.end || held.begin || held.kind || held.state != from) return false;
  }
  Span complete = next(marker, 0, from, 0);
  return complete.kind == 0 && complete.begin == 0 && complete.end == loom::offset::cast<Size>(length) && complete.state == to;
}

static bool all_splits() {
  return splits(TEXT("<|start|>assistant"), 0, 0) && splits(TEXT(" to=self<|message|>"), 0, 2) &&
         splits(TEXT(" to=user<|message|>"), 0, 1) && splits(TEXT("<|message|>"), 0, 1) &&
         splits(TEXT("<|eom|>"), 2, 0) && splits(TEXT("<|eot|>"), 1, 0);
}

LOOM_CHECK_CASE(at_every_stream_boundary) {
  loom::check::expect_equal(all_splits(), true);
}

static bool publication() {
  const Bytes thought = TEXT("test<1 + 2<|e");
  Span ordinary = next(thought, 4, 2, 0);
  Span partial = next(thought, ordinary.end, ordinary.state, 0);
  Span final = next(thought, partial.end, partial.state, 1);
  // The service passes the unconsumed suffix to its structured tool decoder.
  const Bytes tool = TEXT(" to=weather.now<|message|><atem:function_calls> to=user<|message|>");
  Span invocation = next(tool, 0, 0, 1);
  return ordinary.begin == 4 && ordinary.end == 10 && ordinary.kind == 2 &&
         partial.end == 10 && partial.kind == 0 && final.end == 13 && final.kind == 2 &&
         invocation.begin == 0 && invocation.end == 0 && invocation.kind == 0;
}
LOOM_CHECK_CASE(content_and_tool_ownership) {
  loom::check::expect_equal(publication(), true);
}
