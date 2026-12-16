// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/sequence/attention_tiles.h"
#include <loomcxx/check.h>
#include <loomcxx/command.h>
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

constexpr unsigned span_rows = 96;

// The second run resumes the first resident at positions 29..31 after a gap.
// Only the individual fallback owns those rows. The final run begins three
// positions before a page boundary and continues for two adjacent full tiles.
static void prepare_spans(check::ordinal trial, Buffer storage, Buffer shape) {
  auto records = loom::buffer::view<span_rows, 4>(storage, {});
  for (unsigned row = 0; row < span_rows; ++row) {
    bool active = (row >= 3 && row < 12) || (row >= 14 && row < 17) ||
                  (row >= 20 && row < 36) || (row >= 40 && row < 75);
    unsigned resident = row < 20 ? 1 : row < 40 ? 2 : 3;
    unsigned position = row < 20 ? row + 15 : row < 40 ? row + 28 : row + 21;
    view::store(resident, records, row, 0);
    view::store(position, records, row, 1);
    view::store(unsigned(active), records, row, 2);
  }
  // The same boundaries cross workers at width one and fall inside a
  // worker at width 32. The remaining physical records are inactive.
  view::store(unsigned(trial) ? packet_rows : span_rows, loom::buffer::view<1>(shape, {}), 0);
}

[[loom::kernel(configure)]] void classify_spans(Buffer shape, Buffer records, Buffer tiles, Buffer fallback, Buffer count) {
  unsigned physical_rows = view::load(loom::buffer::view<1>(shape, {}), 0);
  attention::classify_tile_spans(loom::index::cast(physical_rows), index{span_rows}, records, tiles, fallback, count);
}

[[loom::kernel(configure)]] void classify_worklist(Buffer shape, Buffer records, Buffer tiles, Buffer fallback, Buffer count) {
  unsigned physical_rows = view::load(loom::buffer::view<1>(shape, {}), 0);
  attention::classify_tile_worklist(loom::index::cast(physical_rows), index{span_rows}, records, tiles, fallback, count);
}

// Each lane has a distinct observation slot, including when its query is inactive.
static unsigned observation(unsigned row, unsigned resident, unsigned origin, unsigned last, bool active) {
  return row | (resident << 7) | (origin << 9) | (last << 16) | (unsigned(active) << 24);
}

[[loom::kernel(configure)]] void inspect_columns(Buffer shape, Buffer records, Buffer tiles, Buffer columns) {
  unsigned physical_rows = view::load(loom::buffer::view<1>(shape, {}), 0);
  unsigned ordinal = kernel::workitem::id.x;
  bool partial = ordinal >= 128;
  unsigned tile = (ordinal % 128) / 16;
  if (tile < attention::tile_count(loom::index::cast(physical_rows), partial, tiles)) {
    auto q = attention::tile_query(loom::index::cast(physical_rows), tile, ordinal % 16, partial, records, tiles);
    auto output = loom::buffer::view<256>(columns, {});
    view::store(observation(q.row, q.resident, q.first_position, q.last_position, q.active), output, ordinal);
  }
}

LOOM_COMMAND_PROGRAM void classify_then_read([[loom::launch]] Buffer shape, Buffer records, Buffer spans, Buffer tiles, Buffer fallback, Buffer count, Buffer columns) {
  [[loom::serial]] {
    kernel::launch<classify_spans>(kernel::workload(1u), shape, records, spans, fallback, count);
    kernel::launch<classify_worklist>(kernel::workload(1u), shape, records, tiles, fallback, count);
    kernel::launch<inspect_columns>(kernel::workload(1u), shape, records, tiles, columns);
  }
}

static void reference_span(Buffer columns, unsigned slot, unsigned first, unsigned phase, unsigned length,
                           unsigned resident, unsigned origin) {
  auto output = loom::buffer::view<256>(columns, {});
  for (unsigned column = 0; column < 16; ++column) {
    bool active = column >= phase && column < phase + length;
    unsigned row = active ? first + column - phase : first;
    view::store(observation(row, resident, origin, origin + phase + length - 1, active), output, slot + column);
  }
}

static void reference_lists(unsigned physical_rows, Buffer tiles, bool with_neighbors) {
  loom::assume(physical_rows <= packet_rows);
  auto ids = loom::buffer::view<packet_rows>(tiles, {});
  view::store(3u, ids, 0);
  view::store(20u, ids, 1);
  view::store(with_neighbors ? 43u | (1u << 22) : 43u, ids, 2);
  view::store(with_neighbors ? 59u | (1u << 13) : 59u, ids, 3);
  for (unsigned i = 4; i <= physical_rows / 16; ++i) view::store(0u, ids, i);
  view::store(2u, ids, physical_rows / 2);
  view::store(3u | (8u << 13), ids, physical_rows / 2 + 1);
  view::store(40u | (15u << 13), ids, physical_rows / 2 + 2);
}

static void reference_spans(Buffer shape, Buffer, Buffer spans, Buffer tiles, Buffer fallback, Buffer count, Buffer columns) {
  unsigned physical_rows = view::load(loom::buffer::view<1>(shape, {}), 0);
  reference_lists(physical_rows, spans, false);
  reference_lists(physical_rows, tiles, true);
  auto individuals = loom::buffer::view<span_rows>(fallback, {});
  unsigned size = 0;
  for (unsigned row = 0; row < span_rows; ++row) {
    if (row < 3 || (row >= 12 && row < 20) || (row >= 36 && row < 40) || row >= 75) {
      loom::assume(size < span_rows);
      view::store(row, individuals, size++);
    }
  }
  view::store(size, loom::buffer::view<1>(count, {}), 0);
  reference_span(columns, 0, 20, 0, 16, 2, 48);
  reference_span(columns, 16, 43, 0, 16, 3, 64);
  reference_span(columns, 32, 59, 0, 16, 3, 80);
  reference_span(columns, 128, 3, 2, 9, 1, 16);
  reference_span(columns, 144, 40, 13, 3, 3, 48);
}

LOOM_CHECK_SCENARIO(partial_tile_ownership) {
  check::trial<2>([](check::ordinal trial, check::entropy) {
    const auto records = check::fill<packet_rows * 4, unsigned>(0);
    const auto spans = check::fill<packet_rows, unsigned>(~0u);
    const auto tiles = check::fill<packet_rows, unsigned>(~0u);
    const auto fallback = check::fill<packet_rows, unsigned>(~0u);
    const auto count = check::fill<1, unsigned>(~0u);
    const auto columns = check::fill<256, unsigned>(~0u);
    const auto shape = check::fill<1, unsigned>(0);
    check::generate<prepare_spans>(trial, records, shape);
    check::compare<classify_then_read, reference_spans>(shape, records, spans, tiles, fallback, count, columns, [&] {
      check::expect_bitwise(spans, spans);
      check::expect_bitwise(tiles, tiles);
      check::expect_bitwise(fallback, fallback);
      check::expect_bitwise(count, count);
      check::expect_bitwise(columns, columns);
    });
  });
}
