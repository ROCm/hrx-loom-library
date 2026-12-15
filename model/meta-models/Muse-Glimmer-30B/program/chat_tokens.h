// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace muse {
// The publisher tokenizes recipient names and ATEM tags as ordinary text
// between these controls. The service consumes the terminal <|eot|>.
enum ChatToken : long long {
  EndMessage = 200007,
  Start = 200022,
  Message = 200023,
};
}  // namespace muse
