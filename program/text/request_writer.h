// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/text/request_members.h"

namespace text::json {
using Byte = unsigned char;
using Bytes = loom::type::buffer<const Byte>;
using Storage = loom::type::buffer<Byte>;
using Size = long long;
using Offset = loom::type::offset;
using Slice = Range;

// Tags of the native json.members_range record.
constexpr Size kString = 0;
constexpr Size kNumber = 1;
constexpr Size kObject = 2;
constexpr Size kArray = 3;
constexpr Size kNull = 6;

[[loom::symbol("text.json.string")]] Bytes decode_string(Bytes source, Size begin, Size length);

[[loom::inline]] static Size length(Bytes value) {
  return static_cast<unsigned long long>(loom::buffer::length(value));
}
[[loom::inline]] static Offset at(Size value) {
  loom::assume(value >= 0);
  return Offset{static_cast<unsigned long long>(value)};
}
[[loom::inline]] static Storage storage(Size size) {
  return loom::buffer::root(
      loom::buffer::alloca<loom::memory_space::private_>(at(size)));
}
[[loom::inline]] static Bytes read_only(Storage value) {
  return loom::buffer::cast<const Byte>(value);
}

[[loom::inline]] static Byte byte(Bytes value, Size index) {
  return loom::buffer::view<1>(value, at(index), {})[0];
}

static inline int compare(Bytes left, Slice a, Bytes right, Slice b) {
  Size common = a.length < b.length ? a.length : b.length;
  int prefix = loom::buffer::compare::bytes(left, at(a.begin), right,
                                            at(b.begin), at(common));
  if (prefix) {
    return prefix;
  }
  return a.length < b.length ? -1 : (a.length > b.length ? 1 : 0);
}

[[loom::inline]] static bool equals_range(Bytes source, Slice range, Bytes name) {
  return compare(source, range, name, {0, length(name)}) == 0;
}
[[loom::inline]] static bool equal(Bytes left, Bytes right) {
  return equals_range(left, {0, length(left)}, right);
}

struct Writer {
  // Growable UTF-8 storage for this rendering transaction.
  Storage output;
  // Number of bytes already written.
  Size used;
  // Number of bytes allocated.
  Size capacity;

  [[loom::inline]] void reserve(Size extra) {
    Size total = used + extra;
    if (total <= capacity) {
      return;
    }
    Size next = capacity * 2;
    if (next < total) {
      next = total;
    }
    Storage allocation = storage(next);
    loom::buffer::copy(output, at(0), allocation, at(0), at(used));
    output = allocation;
    capacity = next;
  }
  [[loom::inline]] void append(Bytes source, Slice range) {
    reserve(range.length);
    loom::buffer::copy(source, at(range.begin), output, at(used),
                       at(range.length));
    used += range.length;
  }
  [[loom::inline]] void append(Bytes source) {
    append(source, {0, length(source)});
  }
  [[loom::inline]] void put(Byte value) {
    reserve(1);
    loom::buffer::view<1>(output, at(used), {})[0] = value;
    ++used;
  }
  [[loom::inline]] Bytes finish() const {
    Storage result = storage(used);
    loom::buffer::copy(output, at(0), result, at(0), at(used));
    return read_only(result);
  }
};

[[loom::inline]] static Writer writer(Size capacity) {
  return {storage(capacity), 0, capacity};
}

[[loom::inline]] static Bytes decoded(Bytes source, Slice raw) {
  return decode_string(source, raw.begin, raw.length);
}

enum class KeyOrder : int { source, top_level, recursive };
enum class Spacing : int { compact, spaced };

// Both sides of this call keep the writer in SSA. Serialization can grow
// the destination and returns its new allocation, capacity, and write cursor.
[[loom::symbol("text.json.write_value")]] Writer write_value(Writer out, Bytes source, Slice value, Size type, KeyOrder order, Spacing spacing);
[[loom::symbol("text.json.write_string")]] Writer write_string(Writer out, Bytes string, Slice range);

static inline void quote(Writer& out, Bytes value, Slice range) {
  out = write_string(out, value, range);
}
static inline void canonical(Writer& out, Bytes source, Slice value, Size type, bool sort_nested = true) {
  out = write_value(out, source, value, type, sort_nested ? KeyOrder::recursive : KeyOrder::top_level, Spacing::compact);
}

}  // namespace text::json
