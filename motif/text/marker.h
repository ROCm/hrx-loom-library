// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>

namespace text {
using Bytes = loom::type::buffer<const unsigned char>;
using Offset = loom::type::offset;

namespace bytes {
[[loom::symbol("text.bytes.find")]] Offset find(Bytes text, Offset start, unsigned needle);
}  // namespace bytes

namespace marker {
[[loom::symbol("text.marker.matches")]] bool matches(Bytes text, Offset position, Bytes marker, bool streaming);
[[loom::symbol("text.marker.find")]] Offset find(Bytes text, Offset start, Bytes marker, bool streaming);
}  // namespace marker
}  // namespace text
