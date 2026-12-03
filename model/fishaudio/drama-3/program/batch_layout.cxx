// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"

#include <loomcxx/index.h>

// The VM packer and the inlined command programs use the same byte layout.
namespace t = loom::type;
namespace batch = fish::batch;

[[loom::inline]] t::index fish_prompt_rows() { return t::index{batch::prompt_rows}; }
[[loom::inline]] t::index fish_batch_slots() { return t::index{batch::slots}; }
[[loom::inline]] unsigned long long fish_prompt_bytes() { return batch::prompt_bytes; }
[[loom::inline]] t::offset fish_span_offset() { return t::offset{batch::spans_at}; }
[[loom::inline]] t::offset fish_member_offset() { return t::offset{batch::members_at}; }
[[loom::inline]] t::offset fish_options_offset() { return t::offset{batch::options_at}; }
[[loom::inline]] t::offset fish_sampler_offset() { return t::offset{batch::seeds_at}; }
[[loom::inline]] t::offset fish_codec_member_offset() { return t::offset{batch::dac_members_at}; }
[[loom::inline]] t::offset fish_query_tiles_offset() { return t::offset{batch::query_tiles_at}; }
[[loom::inline]] t::offset fish_codes_offset() { return t::offset{batch::queued_codes}; }
[[loom::inline]] t::offset fish_row_offset() { return t::offset{batch::rows_at}; }
[[loom::inline]] t::offset fish_current_offset(t::index capacity) {
  return t::offset{batch::rows_at} + loom::index::scale(capacity, t::offset{batch::row_bytes});
}
[[loom::inline]] t::offset fish_successor_offset(t::index capacity) {
  return fish_current_offset(capacity) + loom::index::scale(capacity, t::offset{batch::label_bytes});
}

[[loom::inline]] unsigned long long fish_stream_bytes() { return fish::state::stream_bytes; }
[[loom::inline]] unsigned long long fish_voice_capacity() { return fish::state::voice_capacity; }
[[loom::inline]] unsigned long long fish_voice_origin_v3(unsigned long long ordinal) {
  return ordinal * fish::state::voice_stride;
}
[[loom::inline]] unsigned long long fish_conditioning_bytes() {
  return fish::state::voice_capacity * fish::state::voice_stride;
}
