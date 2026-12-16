// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/thinkingmachines/Inkling-2-Mini/program/depth.h"
#include <loomcxx/check.h>

namespace depth = inkling::depth;

// Label each stored activation by the visit that produced it. Check what a
// depth query reads without constraining which physical slots the plan uses.
static bool reads_boundaries(depth::Sources sources, const unsigned* bank, unsigned count, unsigned midpoint, unsigned current) {
  if (sources.count != count + 1) return false;
  const unsigned boundaries[4] = {0, 6, midpoint, 42};
  unsigned order = sources.order;
  for (unsigned i = 0; i < count; ++i) {
    if (bank[order & (depth::slots - 1)] != boundaries[i]) return false;
    order >>= 3;
  }
  return bank[order & (depth::slots - 1)] == current;
}

static unsigned first_bad_visit() {
  unsigned bank[depth::slots];
  for (unsigned slot = 0; slot < depth::slots; ++slot) bank[slot] = ~0u;
  for (unsigned visit = 0; visit < 48; ++visit) {
    unsigned layer = visit < 6 ? visit : visit < 42 ? 6 + (visit - 6) % 12 : visit - 24;
    unsigned block = layer / 6;
    bool boundary = layer % 6 == 0;
    auto plan = inkling_visit_depth(visit, layer);
    bool restart = visit == 18 || visit == 30;
    unsigned end_slot = plan.previous >> 3;
    if (end_slot >= depth::slots || plan.snapshot >= depth::slots) return visit + 1;
    if (restart) bank[end_slot] = visit;
    if (visit >= 18 && visit < 42) {
      unsigned previous_end = visit < 30 ? 18 : 30;
      if (bank[plan.previous & (depth::slots - 1)] != previous_end - 6 || bank[end_slot] != previous_end) return visit + 1;
    }
    unsigned incoming = restart ? 6 : visit;
    bank[depth::current_slot] = incoming;
    bank[plan.snapshot] = incoming;
    unsigned midpoint = visit < 18 ? 12 : visit < 30 ? 24 : 36;
    if (!reads_boundaries(plan.attention, bank, block + !boundary, midpoint, incoming)) return visit + 1;
    unsigned after_attention = 100 + visit;
    bank[depth::current_slot] = after_attention;
    if (!reads_boundaries(plan.experts, bank, block + 1, midpoint, after_attention)) return visit + 1;
  }
  return 0;
}

LOOM_CHECK_CASE(recurrent_visit_dependencies) {
  loom::check::expect_equal(first_bad_visit(), 0u);
}
