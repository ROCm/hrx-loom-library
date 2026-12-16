// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/linear/lora.h"

using BFloat = std::bfloat16_t;
using Half = std::float16_t;
constexpr unsigned hidden = 2560;

[[loom::kernel(linear::lora::grid<1>)]] void flash_next_lora_attention(const unsigned* epoch, const BFloat* input, const Half* a, const Half* b, float strength, BFloat* output) {
  linear::lora::rank_one<6144, hidden, 1>(epoch[0], nullptr, input, a, b, strength, output);
}

[[loom::kernel(linear::lora::grid<1>)]] void flash_next_lora_shared(const unsigned* epoch, const BFloat* input, const Half* a, const Half* b, float strength, BFloat* output) {
  linear::lora::rank_one<640, hidden, 1>(epoch[0], nullptr, input, a, b, strength, output);
}

[[loom::kernel(linear::lora::grid<10>)]] void flash_next_lora_routed(const unsigned* epoch, const unsigned* experts, const BFloat* input, const Half* a, const Half* b, float strength, BFloat* output) {
  linear::lora::rank_one<640, hidden, 10>(epoch[0], experts, input, a, b, strength, output);
}
