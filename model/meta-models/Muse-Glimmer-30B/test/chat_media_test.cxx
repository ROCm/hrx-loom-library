// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/check.h>

#include "model/meta-models/Muse-Glimmer-30B/program/chat_media.h"

using namespace text::json;
#define TEXT(value) loom::buffer::root(loom::buffer::constant(value))

// A literal marker is ordinary user text. Only pixels create projected spans.
static bool mixed_parts() {
  Storage parts = storage(4 * 24);
  auto words = loom::buffer::view<24>(loom::buffer::cast<unsigned>(parts), at(0), {});
  words[0] = 0; words[1] = 0; words[2] = 9; words[4] = 0;
  words[6] = 1; words[9] = 0; words[10] = 1;
  words[12] = 0; words[13] = 9; words[14] = 1; words[16] = 0;
  words[18] = 1; words[21] = 1; words[22] = 1;
  Storage frames = storage(32);
  auto dimensions = loom::buffer::view<8>(loom::buffer::cast<unsigned>(frames), at(0), {});
  dimensions[0] = 56; dimensions[1] = 28;
  dimensions[4] = 28; dimensions[5] = 28;
  auto result = muse::chat::stills(TEXT("A"), TEXT("<|patch|>!"), read_only(parts), read_only(frames), TEXT("Z"), 4, 4096);
  if (result.count != 2 || length(result.projections) != 72) return false;
  Bytes expected = TEXT("A<|patch|><|image_start|><|patch|><|patch|><|image_end|>!<|image_start|><|patch|><|image_end|>Z");
  auto records = loom::buffer::view<18>(loom::buffer::cast<const unsigned>(result.projections), at(0), {});
  return equal(result.text, expected) &&
         records[0] == 0 && records[1] == 1 && records[2] == 25 && records[3] == 18 && records[4] == 2 && records[5] == 56 && records[6] == 8 &&
         records[7] == 1 && records[8] == 1 && records[9] == 72 && records[10] == 9 && records[11] == 1 && records[12] == 64 && records[13] == 8 &&
         records[14] == 56 && records[15] == 28 && records[16] == 28 && records[17] == 28;
}

LOOM_CHECK_CASE(ordered_projections) {
  loom::check::expect_equal(mixed_parts(), true);
}
