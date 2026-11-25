// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "vision_input.h"
#include <loomcxx/buffer.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace inkling::vision {

using Byte = unsigned char;
using Bytes = loom::type::buffer<const Byte>;
using Storage = loom::type::buffer<Byte>;
using Offset = loom::type::offset;
using Size = long long;

[[loom::import("input", "require")]] void require(int condition, Bytes message);
[[loom::symbol("inkling.chat.string_content")]] bool string_content(Bytes message);

#define LITERAL(text) loom::buffer::root(loom::buffer::constant(text))

[[loom::inline]] static Size size(Bytes bytes) { return static_cast<unsigned long long>(loom::buffer::length(bytes)); }
// Native admission bounds both the content records and decoded geometries.
// Each byte extent below is a nonnegative sum of these bounded fields.
[[loom::inline]] static Offset at(Size value) {
  loom::assume(value >= 0);
  return Offset{static_cast<unsigned long long>(value)};
}
[[loom::inline]] static Storage allocate(Size bytes) {
  return loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_>(at(bytes)));
}

[[loom::inline]] static Size append(Storage out, Size cursor, Bytes source, Size start, Size count) {
  loom::buffer::copy(source, at(start), out, at(cursor), at(count));
  return cursor + count;
}

struct Fragment {
  // Rendered UTF-8 for this message, including its role/name envelopes.
  Bytes text;
  // Seven u32s per image, in prompt order, using message-local byte offsets.
  Bytes projections;
  // Number of projection records at the beginning of projections.
  long long count;
};

// The role header includes any tool name already resolved by the history
// renderer. Text and image parts each retain their own trained envelope.
// The first image token is the learned header. Only the following run is
// replaced by projected rows from this particular frame.
[[loom::symbol("inkling.vision.content")]] Fragment render(Bytes message, Bytes header, Bytes content, Bytes parts, Bytes frames, long long part_count) {
  Bytes text = LITERAL("<|content_text|>");
  Bytes image = LITERAL("<|content_image|>");
  Bytes end = LITERAL("<|end_message|>");
  Size images = size(frames) / 16, count = Size(part_count);
  // A string-valued message supplies its decoded content directly. Only
  // array-valued content has an ordered part directory.
  if (!count) {
    if (!size(content) && !string_content(message))
      return {LITERAL(""), LITERAL(""), 0};
    Storage rendered = allocate(size(header) + size(text) + size(content) + size(end));
    Size cursor = append(rendered, 0, header, 0, size(header));
    cursor = append(rendered, cursor, text, 0, size(text));
    cursor = append(rendered, cursor, content, 0, size(content));
    append(rendered, cursor, end, 0, size(end));
    return {loom::buffer::cast<const Byte>(rendered), LITERAL(""), 0};
  }
  Size plan_bytes = images * 28;
  Storage plan = allocate(plan_bytes);
  auto words = loom::buffer::cast<unsigned>(plan);
  auto descriptions = loom::buffer::cast<const unsigned>(parts);
  auto dimensions = loom::buffer::cast<const unsigned>(frames);

  // Plan the exact fragment once. The second pass writes the UTF-8 without
  // relocating earlier markers or copying a prefix for each additional image.
  Size total = count * (size(header) + size(end));
  for (Size i = 0; i < count; ++i) {
    auto part = loom::buffer::view<6>(descriptions, at(i * 24), {});
    if (part[0] == 0) {
      total += size(text) + part[2];
    } else {
      require(part[0] == 1, LITERAL("Inkling accepts still images in this message"));
      Size frame = part[3];
      auto dim = loom::buffer::view<2>(dimensions, at(frame * 16), {});
      unsigned rows = admitted_rows(dim[0], dim[1]);
      require(rows != 0, LITERAL("Inkling image exceeds 256 visual tokens after padding to a 40-pixel grid"));
      auto record = loom::buffer::view<7>(words, at(frame * 28), {});
      record[0] = unsigned(frame);
      record[1] = 1;
      record[4] = rows;
      record[5] = unsigned(plan_bytes);
      record[6] = 0;
      total += size(image) * (1 + Size(rows));
    }
  }

  Storage rendered = allocate(total);
  Size cursor = 0;
  for (Size i = 0; i < count; ++i) {
    auto part = loom::buffer::view<6>(descriptions, at(i * 24), {});
    cursor = append(rendered, cursor, header, 0, size(header));
    if (part[0] == 0) {
      cursor = append(rendered, cursor, text, 0, size(text));
      cursor = append(rendered, cursor, content, part[1], part[2]);
    } else {
      auto record = loom::buffer::view<7>(words, at(Size(part[3]) * 28), {});
      cursor = append(rendered, cursor, image, 0, size(image));
      Size begin = cursor;
      for (unsigned row = 0; row < record[4]; ++row)
        cursor = append(rendered, cursor, image, 0, size(image));
      record[2] = unsigned(begin);
      record[3] = unsigned(cursor - begin);
    }
    cursor = append(rendered, cursor, end, 0, size(end));
  }
  return {loom::buffer::cast<const Byte>(rendered), loom::buffer::cast<const Byte>(plan), static_cast<long long>(images)};
}

}  // namespace inkling::vision
