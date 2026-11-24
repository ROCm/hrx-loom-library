// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/view.h>

namespace sequence {
using loom::type::dynamic;
using TokenRecords = loom::type::view<loom::type::shape<dynamic, dynamic>, const unsigned>;
using TargetTokens = loom::type::view<loom::type::shape<dynamic>, const unsigned>;
using PublishedTokens = loom::type::view<loom::type::shape<dynamic>, unsigned>;
}  // namespace sequence

loom::type::index sequence_publish_verified_prefix(sequence::TokenRecords inputs, sequence::TargetTokens draws, sequence::PublishedTokens output, unsigned eos);

namespace sequence {
// The first input is the anchor. All three spans contain count token IDs.
[[loom::inline]] inline unsigned publish_verified_prefix(const unsigned* inputs, const unsigned* draws, unsigned* output, unsigned count, unsigned eos) {
  loom::type::index rows{count};
  auto records = loom::buffer::view<dynamic, dynamic>(inputs, {rows, loom::type::index{1}});
  auto selected = loom::buffer::view<dynamic>(draws, {rows});
  auto destination = loom::buffer::view<dynamic>(output, {rows});
  return loom::index::cast<unsigned>(sequence_publish_verified_prefix(records, selected, destination, eos));
}
}  // namespace sequence
