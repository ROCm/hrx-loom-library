// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/text/request_writer.h"

namespace text::tools {
using namespace text::json;

// Only call IDs and names outlive their message. Offsets borrow the complete
// request, whose lifetime covers this one formatting transaction.
static inline void remember(Writer& names, Field id, Field name) {
  if (id.type != kString || !id.value.length) {
    return;
  }
  names.reserve(32);
  auto record = loom::buffer::view<4>(loom::buffer::cast<Size>(names.output),
                                      at(names.used), {});
  record[0] = id.value.begin;
  record[1] = id.value.length;
  record[2] = name.value.begin;
  record[3] = name.value.length;
  names.used += 32;
}

static inline Bytes resolve_name(Bytes source, const Writer& names, Bytes id) {
  Bytes name = loom::buffer::root(loom::buffer::constant(""));
  Size cursor = names.used;
  while (cursor && !length(name)) {
    cursor -= 32;
    auto record = loom::buffer::view<4>(
        loom::buffer::cast<const Size>(names.output), at(cursor), {});
    if (equal(decoded(source, {record[0], record[1]}), id)) {
      name = decoded(source, {record[2], record[3]});
    }
  }
  return name;
}

}  // namespace text::tools
