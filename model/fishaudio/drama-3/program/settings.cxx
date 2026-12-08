// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

namespace fish::batch {
// Consumers see only the declaration so their VM and GPU programs specialize
// from the same model-card value when linked.
[[loom::config("fish.request_capacity")]] const unsigned request_capacity = 8u;
}  // namespace fish::batch
