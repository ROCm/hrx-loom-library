// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/thinkingmachines/Inkling-2-Mini/program/chat_tokens.h"
#include "program/text/output_controls.h"

namespace {
using namespace text::output;
enum Channel : Size { Hidden, Content, Reasoning };
}  // namespace

// Inkling emits a model header followed by either a channel token or a
// function name. Keep the header until one more token decides who owns it.
Span text_output_next_v2(Bytes response, Size previous, Size state, int phase,
                         Bytes records) {
  const Size length = loom::offset::cast<Size>(loom::buffer::length(response));
  const Controls controls{records, 0};
  if (!controls.count()) return {state, previous, length, state};
  const Control token = controls[0];
  if (previous < token.begin) return {state, previous, token.begin, state};

  Size next = state;
  if (token.id == inkling::EndMessage) {
    next = Hidden;
  } else if (state == Hidden) {
    if (token.id == inkling::MessageModel) {
      if (token.end == length) {
        if (phase == 0) return {Hidden, previous, previous, state};
      } else if (controls.count() == 1 || controls[1].begin != token.end) {
        // The tool parser receives the whole frame, including this header.
        return {Hidden, previous, previous, state};
      }
    } else if (token.id == inkling::ContentThinking) {
      next = Reasoning;
    } else if (token.id == inkling::ContentText) {
      next = Content;
    }
  }
  return {Hidden, previous, token.end, next};
}
