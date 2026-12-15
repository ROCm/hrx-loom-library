// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace inkling {
// Generated message framing in the publisher's tokenizer. The service
// consumes the turn's terminal token before either callback.
enum ChatToken : long long {
  MessageModel = 200001,
  ContentText = 200004,
  ContentThinking = 200008,
  EndMessage = 200010,
  InvokeToolJson = 200049,
};
}  // namespace inkling
