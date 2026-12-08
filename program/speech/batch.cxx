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

}  // namespace speech

// Models using this entry retain their registered stage choices in model state.
speech::PackedBatch speech_prepare_batch_v3(speech::Read model, speech::Read, speech::Batch batch) {
  return speech::pack(model, batch);
}
