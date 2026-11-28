// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/sequence/attention_tiles.h"
#include <loomcxx/check.h>
#include <loomcxx/kernel.h>
#include <loomcxx/view.h>

namespace attention = sequence::attention;
namespace check = loom::check;
namespace kernel = loom::kernel;
namespace view = loom::view;
using attention::Buffer;
using loom::type::index;
constexpr unsigned rows = 512;

static kernel::configuration configure(unsigned groups) { return {{groups, 1, 1}, {attention::workers, 1, 1}}; }

[[loom::kernel(configure)]] void classify(unsigned emitted, Buffer records, Buffer tiles, Buffer fallback, Buffer count) {
  attention::classify_tiles(index{rows}, loom::index::cast(emitted), records, tiles, fallback, count);
}

// Three residents supply runs of 32, 8, and 9 rows. Scheduler span 0 ends
// inside the first run. Filtering to each resident's last row leaves three
// isolated positions. Padding can either participate in output or stay idle.
static unsigned prepare(check::ordinal trial, Buffer storage) {
  auto records = loom::buffer::view<rows, 4>(storage, {});
  unsigned mode = static_cast<unsigned>(trial);
  for (unsigned i = 0; i < rows; ++i) {
    bool selected = i < 49;
    if (mode == 2) selected = i == 31 || i == 39 || i == 48;
    if (mode == 3) selected = false;
    view::store(i < 32 ? 4u : i < 40 ? 2u : 9u, records, i, 0);
    view::store(i < 32 ? 9 + i : i < 40 ? i - 32 : i + 8, records, i, 1);
    view::store(unsigned(selected), records, i, 2);
    view::store(i / 13, records, i, 3);
  }
  return mode == 3 ? 0 : mode == 1 ? 49 : rows;
}

static void reference(unsigned emitted, Buffer records, Buffer tiles, Buffer fallback, Buffer count) {
  auto input = loom::buffer::view<rows, 4>(records, {});
  auto tile_ids = loom::buffer::view<rows>(tiles, {});
  auto fallback_ids = loom::buffer::view<rows>(fallback, {});
  auto fallback_count = loom::buffer::view<1>(count, {});
  bool first_run_present = view::load(input, 0, 2) != 0;
  view::store(unsigned(first_run_present), tile_ids, 0);
  for (unsigned i = 1; i <= rows / 16; ++i) view::store(0u, tile_ids, i);
  view::store(first_run_present ? 3u : 0u, tile_ids, rows / 2);
  if (first_run_present) {
    // Absolute positions 9..40 contribute one full tile at position 16 and
    // two partial tiles at positions 9 and 32. The nine-row run starts at 48.
    view::store(7u, tile_ids, 1);
    view::store(0u, tile_ids, rows / 2 + 1);
    view::store(23u, tile_ids, rows / 2 + 2);
    view::store(40u, tile_ids, rows / 2 + 3);
  }
  unsigned published = 0;
  for (unsigned i = 0; i < rows; ++i) {
    if (i < emitted && (!first_run_present || (i >= 32 && i < 40) || i >= 49)) {
      loom::assume(published < rows);
      view::store(i, fallback_ids, published);
      ++published;
    }
  }
  view::store(published, fallback_count, 0);
}

LOOM_CHECK_SCENARIO(attention_tile_lists) {
  check::trial<4>([](check::ordinal trial, check::entropy) {
    const auto input = check::fill<4 * rows, unsigned>(0);
    const unsigned emitted = check::generate<prepare>(trial, input);
    const auto tiles = check::fill<rows, unsigned>(~0u);
    const auto fallback = check::fill<rows, unsigned>(~0u);
    const auto count = check::fill<1, unsigned>(~0u);
    check::compare<classify, reference>(kernel::workload(1u), emitted, input, tiles, fallback, count, [&] {
      check::expect_bitwise(tiles, tiles);
      check::expect_bitwise(fallback, fallback);
      check::expect_bitwise(count, count);
    });
  });
}

LOOM_CHECK_BENCHMARK(classify_attention_rows, attention_tile_lists);
