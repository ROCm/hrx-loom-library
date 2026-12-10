// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/view.h>

namespace sequence::resident {

using Word = unsigned long long;
using Row = loom::type::view<loom::type::shape<5>, const Word>;

struct Binding {
  // Byte origin of the immutable state at the fork.
  Word anchor;
  // Byte origin of the resident's writable state.
  Word writer;
  // This span starts at the fork position.
  bool at_fork;
};

[[loom::symbol("sequence_resident_binding")]] Binding binding(Row entry, Word position);
[[loom::symbol("sequence_resident_read_origin")]] Word read_origin(Row entry, Word position);
[[loom::symbol("sequence_resident_write_origin")]] Word write_origin(Row entry);
[[loom::symbol("sequence_resident_map_origin")]] Word map_origin(Row entry);

// The pointer can name a directory inside a larger buffer. Page-map byte
// offsets are relative to this same pointer.
[[loom::inline]] inline Row row(const Word* directory, __SIZE_TYPE__ resident) {
  return loom::buffer::view<5>(directory + resident * 5, {});
}

[[loom::inline]] inline const unsigned* page_map(const Word* directory, __SIZE_TYPE__ resident) {
  auto origin = static_cast<__SIZE_TYPE__>(map_origin(row(directory, resident)));
  return reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(directory) + origin);
}

}  // namespace sequence::resident
