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

}  // namespace sequence::attention
