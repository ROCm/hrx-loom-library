// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/kernel.h>
#include <stdfloat>

namespace linear::lora {
namespace kernel = loom::kernel;

constexpr unsigned threads = 128;

// The command supplies a workload bound and can disable the launch with zero.
// Eight resident groups per compute unit traverse all live rows by grid stride.
template <unsigned Choices>
static kernel::configuration grid(loom::type::index workload, unsigned units) {
  unsigned count = unsigned(static_cast<long long>(workload)) * Choices;
  unsigned resident = 8 * units;
  return {{count < resident ? count : resident, 1, 1}, {threads, 1, 1}};
}

namespace detail {
[[loom::inline]] static unsigned factor_row(decltype(nullptr), unsigned) { return 0; }
[[loom::inline]] static unsigned factor_row(const unsigned* experts, unsigned row) { return experts[row]; }
}  // namespace detail

// One workgroup reduces A*x once and reuses that coordinate across B's entire
// output row. Routed activations and projections stay in token/choice order.
// Only the two factor rows are selected by expert ID. Strength includes alpha/r.
template <unsigned Inputs, unsigned Outputs, unsigned Choices, typename ExpertIds, typename Factor>
[[loom::inline]] static void rank_one(unsigned tokens, ExpertIds experts, const std::bfloat16_t* input, const Factor* a, const Factor* b, float strength, std::bfloat16_t* projected) {
  using Size = __SIZE_TYPE__;
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < tokens * Choices; row += unsigned(kernel::workgroup::count.x)) {
    unsigned expert = detail::factor_row(experts, row);
    float coordinate = 0.f;
    for (unsigned channel = lane; channel < Inputs; channel += threads) {
      coordinate += float(input[Size(row) * Inputs + channel]) * float(a[Size(expert) * Inputs + channel]);
    }
    float gain = kernel::workgroup::reduce::addf(coordinate) * strength;
    for (unsigned channel = lane; channel < Outputs; channel += threads) {
      Size destination = Size(row) * Outputs + channel;
      projected[destination] = std::bfloat16_t(float(projected[destination]) + gain * float(b[Size(expert) * Outputs + channel]));
    }
  }
}
}  // namespace linear::lora
