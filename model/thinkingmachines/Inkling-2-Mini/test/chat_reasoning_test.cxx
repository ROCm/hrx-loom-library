// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/check.h>

using Bytes = loom::type::buffer<const unsigned char>;
[[loom::symbol("inkling.chat.named_effort")]] Bytes named_effort(Bytes name);
[[loom::symbol("text.bytes.equal")]] bool equal(Bytes left, Bytes right);
struct Reasoning {
  // The model exposes a reasoning channel.
  int enabled;
  // One bit per advertised reasoning name.
  int efforts;
  // Ordinal used when a request omits its effort.
  int default_effort;
};
[[loom::symbol("text_chat_reasoning_v2")]] Reasoning reasoning();

#define TEXT(value) loom::buffer::root(loom::buffer::constant(value))
#define EFFORT(name, number) equal(named_effort(TEXT(name)), TEXT(number))

static bool publisher_levels() {
  Reasoning advertised = reasoning();
  return advertised.enabled == 1 && advertised.efforts == 127 && advertised.default_effort == 4 &&
         EFFORT("none", "0") && EFFORT("minimal", "0.1") && EFFORT("low", "0.2") &&
         EFFORT("medium", "0.7") && EFFORT(" high\t", "0.9") &&
         EFFORT("xhigh", "0.99") && EFFORT("max", "0.99") && EFFORT("unknown", "");
}

LOOM_CHECK_CASE(advertised_reasoning_levels) {
  loom::check::expect_equal(publisher_levels(), true);
}
