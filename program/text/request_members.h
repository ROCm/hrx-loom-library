// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>

namespace text::json {
using Buffer = loom::type::buffer<const unsigned char>;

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
}  // namespace text::json

// The string literal determines the comparison at import time.
#define LOOM_TEXT_JSON_KEY(name) ::text::json::MemberKey<::text::json::has_no_backslash(name)>{::loom::buffer::root(::loom::buffer::constant(name))}
