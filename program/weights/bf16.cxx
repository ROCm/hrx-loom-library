// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "program/weights/bf16.h"

#include <loomcxx/view.h>

#include "program/text/request_members.h"

namespace weights::detail {
using Size = long long;
using text::json::lookup;
using text::json::members;

struct Parameter {
  // SafeTensors descriptor for this entry.
  Bytes metadata;
  // Number of bytes in its indexed payload.
  Size length;
};

[[loom::import("weights", "parameter")]] Parameter parameter(int source, Bytes key, Size start, Size length);
[[loom::import("weights", "input")]] Size input(int source, Bytes key, Size start, Size length, Size offset, Size bytes, Size alignment);
[[loom::import("weights", "input_buffer")]] Size input_buffer(Bytes bytes, Size alignment);
[[loom::import("prepare", "stage")]] int stage(Bytes root, Size tag);
[[loom::import("input", "require")]] void require(int condition, Bytes message);
[[loom::import("json", "parse_i64")]] Size parse_integer(Bytes source, Size start, Size length);
[[loom::symbol("text.json.string")]] Bytes string(Bytes source, Size start, Size length);
[[loom::symbol("text.bytes.equal")]] bool equal(Bytes left, Bytes right);

#define BYTES(literal) loom::buffer::root(loom::buffer::constant(literal))

[[loom::symbol("weights.prepare_bf16")]]
long long prepare_bf16(Bytes key, loom::type::buffer<const int> extents, int rank, int count, Order order) {
  const Size key_length = static_cast<unsigned long long>(loom::buffer::length(key));
  const auto info = parameter(0, key, 0, key_length);
  const auto object = members(info.metadata, 0, static_cast<unsigned long long>(loom::buffer::length(info.metadata)));
  const auto dtype = lookup(info.metadata, object, LOOM_TEXT_JSON_KEY("dtype"));
  require(dtype.type == 0 && equal(string(info.metadata, dtype.value.begin, dtype.value.length), BYTES("BF16")),
          BYTES("Expected a BF16 SafeTensors parameter"));
  const auto shape = lookup(info.metadata, object, LOOM_TEXT_JSON_KEY("shape"));
  require(shape.type == 3, BYTES("Expected a SafeTensors shape array"));
  const auto dimensions = members(info.metadata, shape.value.begin, shape.value.length);
  require(dimensions.count == rank, BYTES("Unexpected rank for BF16 parameter"));
  auto expected = loom::buffer::view<loom::type::dynamic>(extents, {loom::index::cast(rank)});
  for (int i = 0; i < rank; ++i) {
    const auto dim = dimensions[i];
    require(dim.type == 1 && parse_integer(info.metadata, dim.value.begin, dim.value.length) == expected[i],
            BYTES("Unexpected extent for BF16 parameter"));
  }
  require(info.length == 2LL * count, BYTES("BF16 parameter byte length disagrees with its shape"));

  const bool transpose = order != Order::contiguous;
  const bool reverse = order == Order::reverse_transpose;
  const int columns = transpose ? expected[0] : 1;
  const int stride = transpose ? expected[1] : 0;
  // The numeric stage reads this descriptor immediately before the payload.
  const int descriptor[] = {count, columns, reverse ? (columns - 1) * stride : 0, reverse ? -stride : stride};
  input_buffer(loom::buffer::cast<const unsigned char>(loom::buffer::root(descriptor)), 4);
  input(0, key, 0, key_length, 0, info.length, 4);
  stage(BYTES("weights_widen_bf16"), 0);
  return 4LL * count;
}
}  // namespace weights::detail
