// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "attention_tiles.h"
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

namespace sequence::attention {
namespace kernel = loom::kernel;
namespace scalar = loom::scalar;
namespace type = loom::type;
namespace view = loom::view;

using List = type::view<type::shape<type::dynamic>, unsigned>;
using Counts = unsigned __attribute__((ext_vector_type(3)));

constexpr unsigned tile_rows = 16;
constexpr unsigned short_run = 8;
constexpr auto exclusive = kernel::scan_mode::exclusive;

// At most 8,192 rows form 512 full tiles. A tile has at most 511 neighbors on either side.
constexpr unsigned row_bits = 13;
constexpr unsigned neighbor_bits = 9;
constexpr unsigned row_mask = (1u << row_bits) - 1;
constexpr unsigned neighbor_mask = (1u << neighbor_bits) - 1;

[[loom::inline]] TileRun tile_run(unsigned entry) {
  return {entry & row_mask, (entry >> row_bits) & neighbor_mask, entry >> (row_bits + neighbor_bits)};
}

[[loom::inline]] static type::index list_index(unsigned row, type::index extent) {
  auto index = loom::index::cast(row);
  loom::assume(loom::predicate::ge(index, 0));
  loom::assume(loom::predicate::lt(index, extent));
  return index;
}

[[loom::inline]] static unsigned run_end(unsigned right, unsigned first_row, unsigned limit) {
  return right ? first_row + scalar::cttzi(right) : limit;
}

// Bits are ordered by physical row. The prefix sum reserves consecutive output slots.
template <bool record_spans = false>
[[loom::inline]] static void write_ids(unsigned bits, unsigned first_row, unsigned slot, type::index extent, List output, unsigned boundaries = 0, unsigned limit = 0) {
  while (bits) {
    unsigned row = first_row + scalar::cttzi(bits);
    unsigned entry = row;
    if constexpr (record_spans) {
      // bits ^ (bits - 1) covers all positions through the row being emitted.
      unsigned right = boundaries & ~(bits ^ (bits - 1));
      unsigned following = run_end(right, first_row, limit) - row - 1;
      entry |= (following < tile_rows ? following : tile_rows - 1) << row_bits;
    }
    view::store(entry, output, list_index(slot, extent));
    bits &= bits - 1;
    ++slot;
  }
}

// One workgroup of 256 classifies up to 8,192 four-word token records. The first
// three words are resident ID, absolute position, and an active flag. Adjacent
// records belong to the same run when both are active, on the same resident,
// and their positions are consecutive. A scheduler span may end inside a run.
template <bool record_runs, bool record_spans = false>
[[loom::inline]] static void partition_tiles(type::index physical_rows, type::index emitted_rows, Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count) {
  loom::assume(loom::predicate::range(physical_rows, 16, 8192));
  unsigned size = loom::index::cast<unsigned>(physical_rows);
  unsigned limit = loom::index::cast<unsigned>(emitted_rows);
  unsigned worker = kernel::workitem::id.x;
  unsigned width = (size + workers - 1) / workers;
  unsigned first_row = worker * width;
  unsigned remaining = first_row < size ? size - first_row : 0;
  unsigned count = remaining < width ? remaining : width;
  auto input = loom::buffer::view<type::dynamic, 4>(records, {physical_rows});
  auto tile_ids = loom::buffer::view<type::dynamic>(tiles, {physical_rows});
  auto fallback_ids = loom::buffer::view<type::dynamic>(fallback, {physical_rows});

  unsigned boundaries = 0, active = 0, aligned = 0;
  unsigned previous_resident = 0, previous_position = 0, previous_active = 0;
  if (count && first_row) {
    auto previous = list_index(first_row - 1, physical_rows);
    previous_resident = view::load(input, previous, type::index{0});
    previous_position = view::load(input, previous, type::index{1});
    previous_active = view::load(input, previous, type::index{2});
  }
  for (unsigned i = 0; i < count; ++i) {
    auto index = list_index(first_row + i, physical_rows);
    unsigned resident = view::load(input, index, type::index{0});
    unsigned position = view::load(input, index, type::index{1});
    unsigned live = view::load(input, index, type::index{2});
    unsigned bit = 1u << i;
    if (!live || !previous_active || resident != previous_resident || position != previous_position + 1) boundaries |= bit;
    if (live) active |= bit;
    if (position % tile_rows == 0) aligned |= bit;
    previous_resident = resident;
    previous_position = position;
    previous_active = live;
  }

  // A run can span many workers. Carry its closest boundaries in both directions.
  unsigned first_boundary = boundaries ? first_row + scalar::cttzi(boundaries) : size;
  unsigned last_boundary = boundaries ? first_row + 31 - scalar::ctlzi(boundaries) : 0;
  unsigned preceding = kernel::workgroup::scan::maxui<exclusive>(last_boundary);
  unsigned following = kernel::workgroup::scan::minui<exclusive, kernel::scan_direction::reverse>(first_boundary);
  unsigned limit_boundary = following < size ? following : size;
  unsigned first_tile = 0, second_tile = 0;
  unsigned full = 0, partial = 0, individual = 0;
  for (unsigned i = 0; i < count; ++i) {
    unsigned row = first_row + i, bit = 1u << i;
    unsigned through = bit | (bit - 1);
    unsigned left = boundaries & through, right = boundaries & ~through;
    unsigned begin = left ? first_row + 31 - scalar::ctlzi(left) : preceding;
    unsigned end = run_end(right, first_row, limit_boundary);
    if (!(active & bit) || end - begin <= short_run) {
      if (row < limit) individual |= bit;
    } else if ((aligned & bit) && end - row >= tile_rows) {
      if constexpr (record_runs) {
        unsigned before = (row - begin) / tile_rows;
        unsigned after = (end - row) / tile_rows - 1;
        unsigned entry = row | (before << row_bits) | (after << (row_bits + neighbor_bits));
        if (full) second_tile = entry;
        else first_tile = entry;
      }
      full |= bit;
    } else if (row < limit && ((aligned & bit) || begin == row)) {
      partial |= bit;
    }
  }

  // Tile storage has a count and packed IDs in each half. Consumers can read
  // every potential full-tile slot, including zero-padded entries past its count.
  Counts counts = {scalar::ctpopi(full), scalar::ctpopi(partial), scalar::ctpopi(individual)};
  Counts slots = kernel::workgroup::scan::addi<exclusive>(counts);
  unsigned full_count = kernel::workgroup::reduce::addi(counts[0]);
  if constexpr (record_runs) {
    // Each worker covers at most 32 rows. Consecutive full tiles use 16 disjoint rows.
    if (full) view::store(first_tile, tile_ids, list_index(1 + slots[0], physical_rows));
    if (counts[0] == 2) view::store(second_tile, tile_ids, list_index(2 + slots[0], physical_rows));
  } else {
    write_ids(full, first_row, 1 + slots[0], physical_rows, tile_ids);
  }
  write_ids<record_spans>(partial, first_row, size / 2 + 1 + slots[1], physical_rows, tile_ids, boundaries, limit_boundary);
  write_ids(individual, first_row, slots[2], physical_rows, fallback_ids);
  for (unsigned i = full_count + worker; i < size / tile_rows; i += workers)
    view::store(0u, tile_ids, list_index(1 + i, physical_rows));
  if (worker == workers - 1) {
    view::store(full_count, tile_ids, type::index{0});
    view::store(slots[1] + counts[1], tile_ids, list_index(size / 2, physical_rows));
    auto output_count = loom::buffer::view<1>(fallback_count, {});
    view::store(slots[2] + counts[2], output_count, type::index{0});
  }
}

[[loom::inline]] void classify_tiles(type::index physical_rows, type::index emitted_rows, Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count) {
  partition_tiles<false>(physical_rows, emitted_rows, records, tiles, fallback, fallback_count);
}

[[loom::inline]] void classify_tile_runs(type::index physical_rows, type::index emitted_rows, Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count) {
  partition_tiles<true>(physical_rows, emitted_rows, records, tiles, fallback, fallback_count);
}

[[loom::inline]] void classify_tile_worklist(type::index physical_rows, type::index emitted_rows, Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count) {
  partition_tiles<true, true>(physical_rows, emitted_rows, records, tiles, fallback, fallback_count);
}

[[loom::inline]] void classify_tile_spans(type::index physical_rows, type::index emitted_rows, Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count) {
  partition_tiles<false, true>(physical_rows, emitted_rows, records, tiles, fallback, fallback_count);
}

[[loom::inline]] unsigned tile_count(type::index physical_rows, bool partial, Buffer tiles) {
  auto ids = loom::buffer::view<type::dynamic>(tiles, {physical_rows});
  unsigned list = partial ? loom::index::cast<unsigned>(physical_rows) / 2 : 0;
  return view::load(ids, list_index(list, physical_rows));
}

[[loom::inline]] TileQuery tile_query(type::index physical_rows, unsigned tile, unsigned column, bool partial, Buffer records, Buffer tiles) {
  auto ids = loom::buffer::view<type::dynamic>(tiles, {physical_rows});
  unsigned list = partial ? loom::index::cast<unsigned>(physical_rows) / 2 : 0;
  unsigned entry = view::load(ids, list_index(list + 1 + tile, physical_rows));
  unsigned row = entry & row_mask;
  auto input = loom::buffer::view<type::dynamic, 4>(records, {physical_rows});
  auto first = list_index(row, physical_rows);
  unsigned resident = view::load(input, first, type::index{0});
  unsigned position = view::load(input, first, type::index{1});
  unsigned first_column = partial ? position % tile_rows : 0;
  unsigned following = partial ? entry >> row_bits : tile_rows - 1;
  unsigned end_column = first_column + following;
  unsigned last_column = end_column < tile_rows ? end_column : tile_rows - 1;
  unsigned relative = column - first_column;
  bool active = relative <= last_column - first_column;
  unsigned origin = position - first_column;
  return {active, row + (active ? relative : 0), resident, origin, origin + last_column};
}

}  // namespace sequence::attention
