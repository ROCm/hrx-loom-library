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

constexpr unsigned packet_rows = 8192;
constexpr unsigned full_tiles = packet_rows / 16;

// The uninterrupted packet fills both nine-bit neighbor counts to their maximum.
// Splitting between residents keeps the same positions and physical tile IDs.
static unsigned prepare_run(check::ordinal trial, Buffer storage) {
  auto records = loom::buffer::view<packet_rows, 4>(storage, {});
  for (unsigned i = 0; i < packet_rows; ++i) {
    view::store(unsigned(trial) && i >= packet_rows / 2 ? 1u : 0u, records, i, 0);
    view::store(i, records, i, 1);
    view::store(1u, records, i, 2);
  }
  return packet_rows;
}

[[loom::kernel(configure)]] void classify_runs(unsigned size, Buffer records, Buffer tiles, Buffer fallback, Buffer count) {
  auto extent = loom::index::cast(size);
  attention::classify_tile_runs(extent, extent, records, tiles, fallback, count);
}

static void reference_runs(unsigned, Buffer records, Buffer tiles, Buffer, Buffer count) {
  auto input = loom::buffer::view<packet_rows, 4>(records, {});
  auto output = loom::buffer::view<packet_rows>(tiles, {});
  unsigned run_tiles = view::load(input, packet_rows - 1, 0) ? full_tiles / 2 : full_tiles;
  view::store(full_tiles, output, 0);
  view::store(0u, output, packet_rows / 2);
  for (unsigned i = 0; i < full_tiles; ++i) {
    unsigned preceding = i % run_tiles, following = run_tiles - preceding - 1;
    view::store(16 * i | (preceding << 13) | (following << 22), output, 1 + i);
  }
  view::store(0u, loom::buffer::view<1>(count, {}), 0);
}

LOOM_CHECK_SCENARIO(attention_tile_runs) {
  check::trial<2>([](check::ordinal trial, check::entropy) {
    const auto records = check::fill<4 * packet_rows, unsigned>(0);
    const auto size = check::generate<prepare_run>(trial, records);
    const auto tiles = check::fill<packet_rows, unsigned>(~0u);
    const auto fallback = check::fill<packet_rows, unsigned>(~0u);
    const auto count = check::fill<1, unsigned>(~0u);
    check::compare<classify_runs, reference_runs>(kernel::workload(1u), size, records, tiles, fallback, count, [&] {
      check::expect_bitwise(tiles, tiles);
      check::expect_bitwise(fallback, fallback);
      check::expect_bitwise(count, count);
    });
  });
}

static bool decodes_penultimate_tile() {
  auto run = attention::tile_run(8160u | (510u << 13) | (1u << 22));
  return run.row == 8160 && run.preceding == 510 && run.following == 1;
}

LOOM_CHECK_CASE(full_tile_run_entry) {
  const bool decoded = decodes_penultimate_tile();
  check::expect_equal(decoded, true);
}
