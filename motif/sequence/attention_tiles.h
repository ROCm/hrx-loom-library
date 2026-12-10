// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include <loomcxx/buffer.h>

namespace sequence::attention {

using Buffer = loom::type::buffer<unsigned>;
constexpr unsigned workers = 256;

// One workgroup partitions packed token records into full aligned 16-row tiles,
// partial tiles, and individual rows. physical_rows is a multiple of 16 in
// [16, 8192]. emitted_rows bounds the partial and individual lists. Callers
// that need inactive rows cleared supply physical_rows for both extents.
// The tiles buffer holds two halves, each with a count followed by row IDs.
// The individual IDs and their count have separate buffers for indirect launch.
[[loom::symbol("sequence_attention_classify_tiles")]] void classify_tiles(
    loom::type::index physical_rows, loom::type::index emitted_rows,
    Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count);

struct TileRun {
  // First physical row of this complete 16-row tile.
  unsigned row;
  // Number of complete 16-row tiles immediately preceding this tile in its run.
  unsigned preceding;
  // Number of complete 16-row tiles immediately following this tile in its run.
  unsigned following;
};

[[loom::symbol("sequence_attention_tile_run")]] TileRun tile_run(unsigned entry);

// Full-tile entries pack the first row in bits 0..12 and the number of
// consecutive full tiles on either side in bits 13..21 and 22..30. Each
// such tile belongs to the same resident and continues its absolute positions.
// Partial tiles and individual rows retain their ordinary row IDs.
[[loom::symbol("sequence_attention_classify_tile_runs")]] void classify_tile_runs(
    loom::type::index physical_rows, loom::type::index emitted_rows,
    Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count);

// Full entries contain the neighboring complete tiles in the run. Partial
// entries contain their consecutive row extents. Both share a single pass
// over the token records. Individual entries are physical row IDs.
[[loom::symbol("sequence_attention_classify_tile_worklist")]] void classify_tile_worklist(
    loom::type::index physical_rows, loom::type::index emitted_rows,
    Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count);

// As in classify_tiles, full tiles and individual entries are row IDs.
// A partial entry also carries up to 16 consecutive rows from its start.
// The extra extent fits in the same four-byte list slot.
[[loom::symbol("sequence_attention_classify_tile_spans")]] void classify_tile_spans(
    loom::type::index physical_rows, loom::type::index emitted_rows,
    Buffer records, Buffer tiles, Buffer fallback, Buffer fallback_count);

struct TileQuery {
  // This query owns the output row and may publish to it.
  bool active;
  // Physical query row. Inactive columns reuse the tile's first input row.
  unsigned row;
  // Resident owning the continuous run.
  unsigned resident;
  // Absolute position of column zero in the 16-query matrix.
  unsigned first_position;
  // Inclusive final key position available to this tile.
  unsigned last_position;
};

// Number of complete or partial tiles in the worklist. All lanes in a
// workgroup test this once before computing their per-column queries.
[[loom::symbol("sequence_attention_tile_count")]] unsigned tile_count(
    loom::type::index physical_rows, bool partial, Buffer tiles);

// Columns 0..15 share a causal tile. All lanes in a listed tile may read
// their indicated query row, including the inactive lanes needed for WMMA.
// Only active columns can write. tile must be less than tile_count. Partial
// tiles require classify_tile_spans or classify_tile_worklist.
[[loom::symbol("sequence_attention_tile_query")]] TileQuery tile_query(
    loom::type::index physical_rows, unsigned tile, unsigned column, bool partial,
    Buffer records, Buffer tiles);

}  // namespace sequence::attention
