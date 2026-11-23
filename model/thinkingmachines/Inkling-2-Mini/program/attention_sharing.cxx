// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_sharing.h"

namespace attention = inkling::attention;
namespace kernel = loom::kernel;
using Word64 = unsigned long long;
using Size = __SIZE_TYPE__;
constexpr unsigned threads = 128;

static kernel::configuration sharing_grid(unsigned spans, unsigned longest) {
  return {{unsigned(attention::can_share(spans, longest)), 1, 1}, {threads, 1, 1}};
}

LOOM_INLINE static const unsigned* page_table(const Word64* origins, unsigned slot) {
  return reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(origins) + Size(origins[5 * slot + 4]));
}

// Each lane checks a disjoint run of page indices. Once a page differs,
// equal physical IDs farther along the tables cannot extend the shared prefix.
LOOM_INLINE static unsigned common_pages(const unsigned* spans, unsigned count, const Word64* origins, unsigned limit) {
  const unsigned* first = page_table(origins, spans[3]);
  unsigned mismatch = limit;
  for (unsigned page = kernel::workitem::id.x; page < mismatch; page += threads) {
    unsigned id = first[page];
    for (unsigned owner = 1; owner < count; ++owner) {
      if (page_table(origins, spans[owner * 18 + 3])[page] != id) {
        mismatch = page;
        break;
      }
    }
  }
  return kernel::workgroup::reduce::minui(mismatch);
}

LOOM_INLINE static attention::SharedHistory prompt_history(const unsigned* spans, unsigned count, const Word64* origins) {
  unsigned present = ~0u, required = 0, private_tiles = 0, bands = 0;
  for (unsigned i = kernel::workitem::id.x; i < count; i += threads) {
    const unsigned* span = spans + i * 18;
    unsigned rows = span[0], start = span[1];
    unsigned available = start / attention::page_tokens;
    unsigned needed = attention::complete_prefix(start, start + ((rows - 1) & ~31u)) / attention::page_tokens;
    if (available < present) present = available;
    if (needed > required) required = needed;
    private_tiles += (rows + 63) / 64;
    bands += (rows + 15) / 16;
  }
  present = kernel::workgroup::reduce::minui(present);
  required = kernel::workgroup::reduce::maxui(required);
  private_tiles = kernel::workgroup::reduce::addi(private_tiles);
  bands = kernel::workgroup::reduce::addi(bands);
  if (!required || required > present || private_tiles <= (bands + 3) / 4) return {};
  if (common_pages(spans, count, origins, required) != required) return {};
  return {required, 0, bands};
}

LOOM_INLINE static attention::SharedHistory verification_history(const unsigned* spans, unsigned count, const Word64* origins, unsigned longest, unsigned rows) {
  unsigned total = (longest + attention::page_tokens - 1) / attention::page_tokens;
  unsigned limit = total;
  for (unsigned i = kernel::workitem::id.x; i < count; i += threads) {
    unsigned start = spans[i * 18 + 1];
    unsigned visible = start < attention::bias_window ? 0 : (start + 1 - attention::bias_window) / attention::page_tokens;
    if (visible < limit) limit = visible;
  }
  limit = kernel::workgroup::reduce::minui(limit);
  unsigned pages = common_pages(spans, count, origins, limit);
  if (pages < 256 || pages * 2 < total) return {};
  unsigned shards = rows <= 8 ? 64 : rows <= 16 ? 32 : 16;
  unsigned shared = shards * pages / total;
  // The newest page and the current tentative positions belong to each span.
  return {pages, shared < shards ? shared : shards - 1, 0};
}

[[loom::kernel(sharing_grid)]] void inkling_history_sharing(const unsigned* epoch, const Word64* origins, attention::SharedHistory* plan) {
  unsigned rows = epoch[0], spans = epoch[2];
  auto shared = attention::use_prompt_tiles(rows, spans)
                    ? prompt_history(epoch + 10, spans, origins)
                    : verification_history(epoch + 10, spans, origins, epoch[1], rows);
  if (kernel::workitem::id.x == 0) *plan = shared;
}
