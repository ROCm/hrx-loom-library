// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/thinkingmachines/Inkling-2-Mini/program/attention_page.h"
#include <loomcxx/check.h>

namespace attention = inkling::attention;

static bool history_values_are_exact() {
  bool exact = true;
  for (unsigned packet = 0; packet < 16; ++packet) {
    attention::ValuePacket codes{};
    for (unsigned lane = 0; lane < 16; ++lane) {
      auto bits = static_cast<unsigned char>(73 * (packet * 16 + lane) + 19);
      codes[lane] = __builtin_bit_cast(loom::type::float8_e4m3fn_t, bits);
    }
    auto full = attention::decode_values(codes, 1.f / 8.f);
    auto low = attention::decode_half_values(loom::vector::slice<attention::ValueHalfPacket>(codes, 0u), 1.f / 8.f);
    auto high = attention::decode_half_values(loom::vector::slice<attention::ValueHalfPacket>(codes, 8u), 1.f / 8.f);
    auto halves = loom::vector::concat<0, attention::ValueRow>(low, high);
    for (unsigned lane = 0; lane < 16; ++lane) {
      unsigned bits = __builtin_bit_cast(unsigned char, codes[lane]);
      unsigned word = __builtin_bit_cast(unsigned short, full[lane]);
      exact = exact && word == __builtin_bit_cast(unsigned short, halves[lane]);
      if ((bits & 127) == 127) {
        exact = exact && (word & 0x7c00) == 0x7c00 && (word & 0x03ff) != 0 && (word >> 15) == (bits >> 7);
      } else {
        auto expected = std::float16_t(loom::convert<float>(codes[lane]) / 256.f);
        exact = exact && word == __builtin_bit_cast(unsigned short, expected);
      }
    }
  }
  return exact;
}

LOOM_CHECK_CASE(scaled_history_values) {
  loom::check::expect_equal(history_values_are_exact(), true);
}
