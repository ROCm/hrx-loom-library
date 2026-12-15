// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/check.h>

#include "program/text/output_controls.h"

using namespace text::output;
using Offset = loom::type::offset;

[[loom::symbol("text_output_next_v2")]]
Span next(Bytes response, Size previous, Size state, int phase, Bytes controls);

#define TEXT(value) loom::buffer::root(loom::buffer::constant(value))

static Bytes control(Size begin, Size end, Size id) {
  auto storage = loom::buffer::root(
      loom::buffer::alloca<loom::memory_space::private_>(Offset{3 * sizeof(Size)}));
  auto row = loom::buffer::view<3>(loom::buffer::cast<Size>(storage), Offset{0}, {});
  row[0] = begin;
  row[1] = end;
  row[2] = id;
  return loom::buffer::cast<const unsigned char>(storage);
}

// The recipient can span many ordinary tokens. The message token arrives
// atomically, and a literal spelling cannot close a recipient.
static bool recipient(Bytes header, Size prefix, Size channel) {
  for (Size n = 1; n <= prefix; ++n) {
    const Offset length = loom::offset::cast(n);
    auto part = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_>(length));
    loom::buffer::copy(header, Offset{0}, part, Offset{0}, length);
    Span held = next(loom::buffer::cast<const unsigned char>(part), 0, 0, 0, TEXT(""));
    if (held.end || held.begin || held.kind || held.state) return false;
  }
  const Size end = loom::offset::cast<Size>(loom::buffer::length(header));
  Span literal = next(header, 0, 0, 0, TEXT(""));
  Span complete = next(header, 0, 0, 0, control(prefix, end, 200023));
  return !literal.end && !complete.kind && !complete.begin &&
         complete.end == (channel ? end : 0) && complete.state == channel;
}

static bool recipients() {
  return recipient(TEXT(" to=self<|message|>"), 8, 2) &&
         recipient(TEXT(" to=user<|message|>"), 8, 1) &&
         recipient(TEXT("<|message|>"), 0, 1) &&
         recipient(TEXT(" to=weather.now<|message|>"), 15, 0);
}

LOOM_CHECK_CASE(recipient_and_tool_ownership) {
  loom::check::expect_equal(recipients(), true);
}

static bool publication() {
  const Bytes text = TEXT("test<|eom|>");
  const Bytes records = control(4, 11, 200007);
  Span literal = next(text, 0, 2, 0, TEXT(""));
  Span ordinary = next(text, 0, 2, 0, records);
  Span end = next(text, ordinary.end, ordinary.state, 0, records);
  return literal.kind == 2 && literal.end == 11 && literal.state == 2 &&
         ordinary.kind == 2 && ordinary.end == 4 && ordinary.state == 2 &&
         end.kind == 0 && end.begin == 4 && end.end == 11 && end.state == 0;
}

LOOM_CHECK_CASE(only_a_token_closes_reasoning) {
  loom::check::expect_equal(publication(), true);
}
