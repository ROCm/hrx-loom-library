// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/view.h>

#include "program/weights/bf16.h"

namespace inkling {
using weights::Bytes;
using enum weights::Order;
using weights::widen_bf16;
using Offset = loom::type::offset;
#define BYTES(literal) loom::buffer::root(loom::buffer::constant(literal))

static Offset length(Bytes bytes) { return loom::buffer::length(bytes); }

static bool matches(Bytes key, Offset start, Bytes suffix) {
  return length(key) - start == length(suffix) &&
         loom::buffer::compare::bytes(key, start, suffix, Offset{0}, length(suffix)) == 0;
}

// Preserve the decimal layer from the logical name. The weight loader
// resolves the resulting key while preparing this parameter.
static Bytes layer_key(Bytes key, Offset digits, Bytes suffix) {
  auto prefix = BYTES("model.llm.layers.");
  auto tail = length(prefix) + digits;
  auto result = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_>(tail + length(suffix)));
  loom::buffer::copy(prefix, Offset{0}, result, Offset{0}, length(prefix));
  loom::buffer::copy(key, Offset{4}, result, length(prefix), digits);
  loom::buffer::copy(suffix, Offset{0}, result, tail, length(suffix));
  return loom::buffer::cast<const unsigned char>(result);
}

[[loom::symbol("inkling.prepare_publisher_weight")]]
long long prepare_publisher_weight(Bytes key) {
  if (length(key) < Offset{7} ||
      loom::buffer::compare::bytes(key, Offset{0}, BYTES("blk."), Offset{0}, Offset{4})) return 0;
  int layer = 0;
  unsigned end = 4;
  // Physical layers are 0..23. A longer decimal field is a different key.
  for (; end < 6; ++end) {
    const auto digit = loom::buffer::view<1>(key, Offset{end}, {})[0];
    if (digit < '0' || digit > '9') break;
    layer = layer * 10 + digit - '0';
  }
  if (end == 4 || layer >= 24) return 0;
  const Offset start{end};
  const Offset digits{end - 4};
  if (matches(key, start, BYTES(".attn_q_clip.weight")))
    return widen_bf16<contiguous, 24, 128>(layer_key(key, digits, BYTES(".attn.q_l2_clip.scale")));
  if (matches(key, start, BYTES(".attn_rel_clip.weight")))
    return widen_bf16<contiguous, 24, 16>(layer_key(key, digits, BYTES(".attn.rel_l2_clip.scale")));
  if (matches(key, start, BYTES(".attn_rel_bias.weight")))
    return widen_bf16<transpose, 16, 1024>(layer_key(key, digits, BYTES(".attn.rel_logits_proj.proj")));
  if (matches(key, start, BYTES(".attn_post_conv.weight")))
    return widen_bf16<contiguous, 2304, 1, 4>(layer_key(key, digits, BYTES(".attn_sconv.weight")));
  if (matches(key, start, BYTES(".ffn_post_conv.weight")))
    return widen_bf16<contiguous, 2304, 1, 4>(layer_key(key, digits, BYTES(".mlp_sconv.weight")));
  const bool k = matches(key, start, BYTES(".attn_k_conv.weight"));
  if (k || matches(key, start, BYTES(".attn_v_conv.weight"))) {
    if (layer % 6 == 5)
      return widen_bf16<reverse_transpose, 4, 1024>(
          layer_key(key, digits, k ? BYTES(".attn.k_sconv.static_w") : BYTES(".attn.v_sconv.static_w")));
    return widen_bf16<contiguous, 1024, 1, 4>(
        layer_key(key, digits, k ? BYTES(".attn.k_sconv.weight") : BYTES(".attn.v_sconv.weight")));
  }
  return 0;
}
}  // namespace inkling
