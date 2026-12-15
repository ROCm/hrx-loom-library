// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/meta-models/Muse-Glimmer-30B/program/chat_tokens.h"
#include "motif/text/marker.h"
#include "program/text/output_controls.h"

namespace {
using namespace text::output;
enum Channel : Size { Header, Content, Reasoning };

[[loom::inline]] static bool recipient(Bytes response, Size begin, Size end,
                                      const unsigned char* spelling) {
  const Bytes name = loom::buffer::root(spelling);
  const Size length = loom::offset::cast<Size>(loom::buffer::length(name));
  loom::assume(begin >= 0);
  return end - begin == length &&
         text::marker::matches(response, loom::offset::cast(begin), name, false);
}
}  // namespace

// The prompt supplies the first <|start|>assistant. Subsequent messages
// generate that prefix. Only the message token completes a recipient name.
Span text_output_next_v2(Bytes response, Size previous, Size state, int phase,
                         Bytes records) {
  const Controls controls{records, 0};
  if (!controls.count()) {
    const Size length = loom::offset::cast<Size>(loom::buffer::length(response));
    return {state, previous, state == Header ? previous : length, state};
  }
  const Control token = controls[0];
  if (state != Header) {
    if (previous < token.begin) return {state, previous, token.begin, state};
    const Size next = token.id == muse::EndMessage ? Header : state;
    return {Header, previous, token.end, next};
  }

  if (token.id == muse::Start && token.begin == previous) {
    const Bytes role = loom::buffer::root(loom::buffer::constant("assistant"));
    loom::assume(token.end >= 0);
    if (!text::marker::matches(response, loom::offset::cast(token.end), role, false)) {
      return {Header, previous, previous, Header};
    }
    const Size length = loom::offset::cast<Size>(loom::buffer::length(role));
    return {Header, previous, token.end + length, Header};
  }
  if (token.id == muse::Message) {
    if (previous == token.begin ||
        recipient(response, previous, token.begin, loom::buffer::constant(" to=user"))) {
      return {Header, previous, token.end, Content};
    }
    if (recipient(response, previous, token.begin, loom::buffer::constant(" to=self"))) {
      return {Header, previous, token.end, Reasoning};
    }
    // A named tool owns the entire suffix, starting at " to=".
    return {Header, previous, previous, Header};
  }
  return {Header, previous, token.end, Header};
}
