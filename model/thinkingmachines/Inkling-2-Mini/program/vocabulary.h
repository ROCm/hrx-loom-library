// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace inkling {

constexpr unsigned vocabulary = 200058;

// Unpacking a request produces one record for each target prediction.
struct ScoreRow {
  // Row in the final normalized hidden states.
  unsigned hidden;
  // Slot in the complete epoch's target token IDs.
  unsigned destination;
};

static_assert(sizeof(ScoreRow) == 2 * sizeof(unsigned));

namespace draft {

constexpr unsigned proposals = 7;

// One request's tentative words and the running estimate used to decide
// whether another verification row pays for itself.
struct Selection {
  // Ordered proposal IDs. Sampling can replace the greedy choice at each step.
  unsigned tokens[proposals];
  // Estimated probability that the target accepts the entire prefix so far.
  float survival;
  // Expected output count, including the correction or bonus from the target.
  float expected;
};

static_assert(sizeof(Selection) == 9 * sizeof(unsigned));

}  // namespace draft
}  // namespace inkling
