// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace text::json {
using Buffer = loom::type::buffer<const unsigned char>;

struct Range {
  // First byte in the original JSON source.
  long long begin;
  // Number of source bytes, excluding both quotes for strings.
  long long length;
};

struct Field {
  // Raw object key. Array elements have an empty key range.
  Range key;
  // Raw member value, including any original escape spellings.
  Range value;
  // Native JSON type, or -1 for an absent member.
  long long type;
};

struct Members {
  // Owned five-word rows in source order. Their ranges borrow the input.
  Buffer records;
  // Container kind returned by the native reader.
  int kind;
  // Number of rows.
  long long count;

  [[loom::inline]] Field operator[](long long index) const {
    const auto position = index * static_cast<long long>(5 * sizeof(long long));
    loom::assume(position >= 0);
    auto row = loom::buffer::view<5>(loom::buffer::cast<const long long>(records),
                                     loom::type::offset{static_cast<unsigned long long>(position)}, {});
    return {{row[0], row[1]}, {row[2], row[3]}, row[4]};
  }
};

[[loom::import("json", "members_range")]]
Members members(Buffer source, long long begin, long long length);

template <bool Literal>
struct MemberKey {
  // Decoded UTF-8 bytes of the property name.
  Buffer name;
};

template <__SIZE_TYPE__ N>
consteval bool has_no_backslash(const char (&name)[N]) {
  for (__SIZE_TYPE__ i = 0; i < N - 1; ++i) {
    if (name[i] == '\\') return false;
  }
  return true;
}

[[loom::symbol("text.json.member.find")]]
long long find_member(Buffer source, Buffer rows, long long count, Buffer key);
namespace detail {
[[loom::symbol("text.json.member.find_literal")]]
long long find_literal(Buffer source, Buffer rows, long long count, Buffer key);
}  // namespace detail

template <bool Literal>
[[loom::inline]] long long find_member(Buffer source, Buffer rows, long long count, MemberKey<Literal> key) {
  if constexpr (Literal) return detail::find_literal(source, rows, count, key.name);
  return find_member(source, rows, count, key.name);
}

// Several lookups can borrow the same parsed object. Later members override
// earlier spellings of the same decoded name.
template <typename Key>
inline Field lookup(Buffer source, Members entries, Key key) {
  const auto row = find_member(source, entries.records, entries.count, key);
  if (row < 0) return {{0, 0}, {0, 0}, -1};
  return entries[row];
}
}  // namespace text::json

// The string literal determines the comparison at import time.
#define LOOM_TEXT_JSON_KEY(name) ::text::json::MemberKey<::text::json::has_no_backslash(name)>{::loom::buffer::root(::loom::buffer::constant(name))}
