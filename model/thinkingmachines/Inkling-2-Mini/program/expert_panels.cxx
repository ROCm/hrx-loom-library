// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/target.h>

namespace kernel = loom::kernel;
using Epoch = loom::type::buffer<const unsigned>;

constexpr unsigned experts = 128;
constexpr unsigned choices = 8;
constexpr unsigned panel_width = 8;

// Both contractions consume records {expert, length, row_slot[8]}. The packed
// row_slot is the original token index times eight plus its router choice.
// A singleton goes straight from the router to the two contractions.
static kernel::configuration row_groups(Epoch epoch) {
  unsigned rows = loom::view::load(loom::buffer::view<1>(epoch, {}), 0);
  return {{rows > 1 ? experts : 0u, 1, 1}, {loom::target::subgroup::size(), 1, 1}};
}

[[loom::kernel(row_groups)]] void inkling_expert_rows(const unsigned* epoch, const unsigned* routes, unsigned* plan) {
  unsigned rows = epoch[0];
  unsigned expert = kernel::workgroup::id.x;
  unsigned lane = kernel::subgroup::lane_id();
  unsigned width = kernel::subgroup::size();
  unsigned count = 0;
  for (unsigned first = 0; first < rows; first += width) {
    unsigned row = first + lane;
    unsigned slot = choices;
    if (row < rows) {
      [[loom::unroll]] for (unsigned i = 0; i < choices; ++i) {
        if (routes[row * choices + i] == expert) slot = i;
      }
    }
    unsigned included = kernel::subgroup::scan::addi(unsigned(slot < choices));
    if (slot < choices) {
      plan[experts + expert * rows + count + included - 1] = row * choices + slot;
    }
    count += kernel::subgroup::broadcast(included, width - 1);
  }
  if (!lane) plan[expert] = count;
}

static kernel::configuration panel_group(Epoch epoch) {
  unsigned rows = loom::view::load(loom::buffer::view<1>(epoch, {}), 0);
  return {{rows > 1 ? 1u : 0u, 1, 1}, {experts, 1, 1}};
}

[[loom::kernel(panel_group)]] void inkling_expert_panels(const unsigned* epoch, unsigned* plan) {
  unsigned rows = epoch[0];
  unsigned expert = kernel::workitem::id.x;
  unsigned count = plan[expert];
  unsigned panels = (count + panel_width - 1) / panel_width;
  unsigned end = kernel::workgroup::scan::addi(panels);
  unsigned base = experts + experts * rows;
  if (expert == experts - 1) plan[base] = end;
  for (unsigned panel = 0; panel < panels; ++panel) {
    unsigned record = base + 1 + (2 + panel_width) * (end - panels + panel);
    unsigned remaining = count - panel * panel_width;
    unsigned active = remaining < panel_width ? remaining : panel_width;
    plan[record] = expert;
    plan[record + 1] = active;
    [[loom::unroll]] for (unsigned i = 0; i < panel_width; ++i) {
      plan[record + 2 + i] = i < active ? plan[experts + expert * rows + panel * panel_width + i] : 0;
    }
  }
}
