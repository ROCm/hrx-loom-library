// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "program/text/request_writer.h"

namespace text::json {

[[loom::import("json", "unescape")]] Size unescape(Bytes source, Size begin,
                                                   Size length, Storage target,
                                                   Size offset);

[[loom::symbol("text.json.write_string")]] Writer write_string(Writer out, Bytes text, Slice range) {
  const Bytes hex = loom::buffer::root(loom::buffer::constant("0123456789abcdef"));
  out.put('"');
  Size start = range.begin;
  Size end = start + range.length;
  for (Size i = start; i < end; ++i) {
    Byte c = byte(text, i);
    if (c >= 32 && c != '"' && c != '\\') {
      continue;
    }
    out.append(text, {start, i - start});
    out.put('\\');
    if (c == '"' || c == '\\') {
      out.put(c);
    } else if (c == 8) {
      out.put('b');
    } else if (c == 9) {
      out.put('t');
    } else if (c == 10) {
      out.put('n');
    } else if (c == 12) {
      out.put('f');
    } else if (c == 13) {
      out.put('r');
    } else {
      out.append(loom::buffer::root(loom::buffer::constant("u00")));
      out.put(byte(hex, c >> 4));
      out.put(byte(hex, c & 15));
    }
    start = i + 1;
  }
  out.append(text, {start, end - start});
  out.put('"');
  return out;
}

// The work stack stores source ranges and punctuation. Container expansion
// retains integer records only, so nested schemas need no recursive VM calls.
static void push(Writer& stack, Slice range, Size type) {
  stack.reserve(24);
  auto words = loom::buffer::view<3>(loom::buffer::cast<Size>(stack.output),
                                     at(stack.used), {});
  words[0] = range.begin;
  words[1] = range.length;
  words[2] = type;
  stack.used += 24;
}

[[loom::symbol("text.json.write_value")]] Writer write_value(Writer out, Bytes source, Slice initial, Size initial_type, KeyOrder key_order, Spacing spacing) {
  Writer stack = writer(192);
  push(stack, initial, initial_type);
  while (stack.used) {
    stack.used -= 24;
    auto words = loom::buffer::view<3>(
        loom::buffer::cast<const Size>(stack.output), at(stack.used), {});
    Slice value{words[0], words[1]};
    Size type = words[2];
    if (type < 0) {
      out.put(static_cast<Byte>(-type));
      continue;
    }
    if (type == kString) {
      Bytes text = decoded(source, value);
      quote(out, text, {0, length(text)});
      continue;
    }
    if (type != kObject && type != kArray) {
      out.append(source, value);
      continue;
    }
    Members entries = members(source, value.begin, value.length);
    bool object = type == kObject;
    out.put(object ? '{' : '[');
    push(stack, {}, object ? -'}' : -']');
    auto* order = loom::buffer::alloca<Size, loom::memory_space::private_>(
        loom::type::index{entries.count * 3});
    auto* offsets = order + entries.count;
    auto* sizes = offsets + entries.count;
    bool sorted = object && (key_order == KeyOrder::recursive || (key_order == KeyOrder::top_level && value.begin == initial.begin));
    Storage keys = storage(sorted ? value.length : 0);
    Size key_end = 0;
    for (Size i = 0; i < entries.count; ++i) {
      Size insert = i;
      if (sorted) {
        Field f = entries[i];
        offsets[i] = key_end;
        sizes[i] = unescape(source, f.key.begin, f.key.length, keys, key_end);
        key_end += sizes[i];
        while (insert > 0) {
          Size prior = order[insert - 1];
          if (compare(read_only(keys), {offsets[prior], sizes[prior]},
                      read_only(keys), {offsets[i], sizes[i]}) <= 0) {
            break;
          }
          order[insert] = prior;
          --insert;
        }
      }
      order[insert] = i;
    }
    for (Size i = entries.count; i > 0; --i) {
      Field child = entries[order[i - 1]];
      push(stack, child.value, child.type);
      if (object) {
        if (spacing == Spacing::spaced) push(stack, {}, -' ');
        push(stack, {}, -':');
        push(stack, child.key, 0);
      }
      if (i > 1) {
        if (spacing == Spacing::spaced) push(stack, {}, -' ');
        push(stack, {}, -',');
      }
    }
  }
  return out;
}

}  // namespace text::json
