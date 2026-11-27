// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/numeric.h>
#include <loomcxx/template.h>
#include <stdfloat>

namespace inkling::controller {

using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));

// The same specialization selects the parameter's physical name and shape.
// A kernel built for one checkpoint has one load width for every coefficient.
LOOM_TEMPLATE_DECL("inkling.controller.bf16") bool bf16_weights();

template <class Value, class Narrow>
[[loom::inline]] static Value load(const void* weights, unsigned index) {
  if (bf16_weights()) return loom::convert<Value>(static_cast<const Narrow*>(weights)[index]);
  return static_cast<const Value*>(weights)[index];
}

}  // namespace inkling::controller
