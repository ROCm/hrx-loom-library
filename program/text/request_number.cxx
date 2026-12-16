// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace request_number {
using Bytes = loom::type::buffer<const unsigned char>;
using Storage = loom::type::buffer<unsigned char>;

[[loom::symbol("text.bytes.range")]] Bytes range(Bytes source, long long begin, long long length);

namespace {
// The 17 significant digits, decimal point, sign, and exponent fit in 24 bytes.
struct DecimalText {
  // Storage for the complete formatted number.
  Storage storage;
  // Number of initialized bytes.
  unsigned size;

  void put(unsigned char value) {
    loom::assume(size < 24);
    auto text = loom::buffer::view<24>(storage, loom::type::offset{0}, {});
    text[size++] = value;
  }
};

int write_decimal(Storage storage, unsigned long long digits, unsigned long long place, int exponent) {
  if (digits == place * 10) {
    digits /= 10;
    ++exponent;
  }
  DecimalText out{storage, 0};
  if (exponent < 0 && exponent >= -4) {
    out.put('0');
    out.put('.');
    for (int i = -1; i > exponent; --i) out.put('0');
  }
  while (place) {
    out.put(static_cast<unsigned char>('0' + digits / place));
    digits %= place;
    place /= 10;
    if (exponent < -4 && place && out.size == 1) out.put('.');
  }
  if (exponent < -4) {
    out.put('e');
    out.put('-');
    unsigned power = static_cast<unsigned>(-exponent);
    if (power >= 100) out.put(static_cast<unsigned char>('0' + power / 100));
    out.put(static_cast<unsigned char>('0' + power / 10 % 10));
    out.put(static_cast<unsigned char>('0' + power % 10));
  }
  return out.size;
}
// A dyadic fraction needs at most 1,076 bits of remainder, including the two
// guard bits used for binary64 rounding boundaries. Ordinary fractions use two
// words. Multiplying by ten gives the next decimal digit and a new remainder.
struct Digit {
  // Integral digit after scaling.
  unsigned value;
  // Whether any fractional bits remain.
  bool inexact;
  // Sign of the remainder compared with one half.
  int half;
};

Digit advance(unsigned* words, unsigned top, unsigned used) {
  unsigned long long carry = 0;
  bool sticky = false;
  for (unsigned i = 0; i < top; ++i) {
    unsigned long long next = 10ULL * words[i] + carry;
    words[i] = static_cast<unsigned>(next);
    sticky |= words[i] != 0;
    carry = next >> 32;
  }
  unsigned long long next = 10ULL * words[top] + carry;
  unsigned long long unit = 1ULL << used;
  unsigned long long remainder = next & (unit - 1);
  words[top] = static_cast<unsigned>(remainder);
  int half = remainder * 2 < unit ? -1 : (remainder * 2 > unit || sticky ? 1 : 0);
  return {static_cast<unsigned>(next >> used), sticky || remainder != 0, half};
}
}  // namespace

// Shortest round-trip decimal for a request fraction in [0, 1]. Values outside
// the unit interval return an empty string. Exponents below -4 use scientific
// notation, as in Python templates.
[[loom::symbol("text.format_fraction")]] Bytes format_fraction(double value) {
  if (!(value > 0 && value < 1)) {
    if (value == 0) return loom::buffer::root(loom::buffer::constant("0"));
    if (value == 1) return loom::buffer::root(loom::buffer::constant("1"));
    return loom::buffer::root(loom::buffer::constant(""));
  }
  using Word = unsigned long long;
  Word bits = __builtin_bit_cast(Word, value);
  unsigned biased = static_cast<unsigned>(bits >> 52);
  Word fraction = bits & ((1ULL << 52) - 1);
  Word mantissa = biased ? fraction | (1ULL << 52) : fraction;
  unsigned shift = (biased ? 1075 - biased : 1074) + 2;
  unsigned top = (shift - 1) / 32, used = (shift - 1) % 32 + 1;
  // The midpoints to the adjacent floats bound the decimals rounding to value.
  // At a normal power of two the preceding float is only half as far away.
  Word center = mantissa * 4, low = center - (biased > 1 && !fraction ? 1 : 2), high = center + 2;
  unsigned lower[34] = {static_cast<unsigned>(low), static_cast<unsigned>(low >> 32)};
  unsigned exact[34] = {static_cast<unsigned>(center), static_cast<unsigned>(center >> 32)};
  unsigned upper[34] = {static_cast<unsigned>(high), static_cast<unsigned>(high >> 32)};
  bool inclusive = (mantissa & 1) == 0;
  int exponent = 0;
  unsigned upper_lead = 0;
  Word digits = 0, place = 1;
  for (;;) {
    Digit below = advance(lower, top, used), current = advance(exact, top, used), above = advance(upper, top, used);
    if (digits) place *= 10;
    else --exponent;
    digits = digits * 10 + current.value;
    upper_lead = upper_lead * 10 + above.value - current.value;
    bool down = below.value < current.value || (!below.inexact && inclusive);
    bool up = upper_lead > 1 || (upper_lead == 1 && (above.inexact || inclusive));
    if (down || up) {
      bool round_up = up && (!down || current.half > 0 || (current.half == 0 && (digits & 1)));
      auto output = loom::buffer::root(loom::buffer::alloca<loom::memory_space::private_>(loom::type::offset{24}));
      int size = write_decimal(output, digits + round_up, place, exponent);
      return range(loom::buffer::cast<const unsigned char>(output), 0, size);
    }
  }
}
}  // namespace request_number
