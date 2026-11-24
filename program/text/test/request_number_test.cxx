// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/check.h>

using Bytes = loom::type::buffer<const unsigned char>;
[[loom::symbol("text.format_fraction")]] Bytes format_fraction(double value);
[[loom::symbol("text.bytes.equal")]] bool equal(Bytes left, Bytes right);

#define FRACTION_MATCHES(value, text) equal(format_fraction(value), loom::buffer::root(loom::buffer::constant(text)))

static bool fixed_and_scientific_fractions() {
  return FRACTION_MATCHES(-0., "0") &&
         FRACTION_MATCHES(1., "1") &&
         FRACTION_MATCHES(-0.1, "") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 0x7ff8000000000000ULL), "") &&
         FRACTION_MATCHES(0.99, "0.99") &&
         FRACTION_MATCHES(0.0001, "0.0001") &&
         FRACTION_MATCHES(0.00001, "1e-05") &&
         FRACTION_MATCHES(1.2345678901234568e-05, "1.2345678901234568e-05") &&
         FRACTION_MATCHES(0.00012345678901234567, "0.00012345678901234567");
}

LOOM_CHECK_CASE(fixed_and_scientific_fractions_case) {
  loom::check::expect_equal(fixed_and_scientific_fractions(), true);
}

static bool binary_rounding_boundaries() {
  return FRACTION_MATCHES(__builtin_bit_cast(double, 1ULL), "5e-324") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 2ULL), "1e-323") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 0x000fffffffffffffULL), "2.225073858507201e-308") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 0x0010000000000000ULL), "2.2250738585072014e-308") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 0x3fdfffffffffffffULL), "0.49999999999999994") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 0x3fe0000000000000ULL), "0.5") &&
         FRACTION_MATCHES(__builtin_bit_cast(double, 0x3fe0000000000001ULL), "0.5000000000000001");
}

LOOM_CHECK_CASE(binary_rounding_boundaries_case) {
  loom::check::expect_equal(binary_rounding_boundaries(), true);
}
