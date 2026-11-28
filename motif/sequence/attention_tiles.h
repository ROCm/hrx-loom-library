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

}  // namespace sequence::attention
