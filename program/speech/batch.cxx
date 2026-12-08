// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch.h"
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace speech {

// The speech service emits one little-endian triple of u64s per selected row.
static_assert(sizeof(Member) == 3 * sizeof(Size));

[[loom::inline]] Size size(Read directory) {
  return static_cast<Size>(loom::buffer::length(directory)) / sizeof(Member);
}

[[loom::inline]] Member member(Read directory, Size ordinal) {
  auto words = loom::buffer::cast<const Size>(directory);
  auto count = loom::type::index{static_cast<long long>(size(directory))};
  auto position = loom::type::index{static_cast<long long>(ordinal)};
  loom::assume(loom::predicate::ge(position, 0));
  loom::assume(loom::predicate::lt(position, count));
  auto records = loom::buffer::view<loom::type::dynamic, 3>(words, {count});
  return {records[position, 0], records[position, 1], records[position, 2]};
}

static_assert(sizeof(ContextMember) == 5 * sizeof(Size));

[[loom::inline]] Size context_size(Read directory) { return static_cast<Size>(loom::buffer::length(directory)) / sizeof(ContextMember); }

[[loom::inline]] ContextMember context_member(Read directory, Size ordinal) {
  auto words = loom::buffer::cast<const Size>(directory);
  auto count = loom::type::index{static_cast<long long>(context_size(directory))};
  auto i = loom::type::index{static_cast<long long>(ordinal)};
  loom::assume(loom::predicate::ge(i, 0));
  loom::assume(loom::predicate::lt(i, count));
  auto records = loom::buffer::view<loom::type::dynamic, 5>(words, {count});
  return {records[i, 0], records[i, 1], records[i, 2], records[i, 3], records[i, 4]};
}

}  // namespace speech
