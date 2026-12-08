// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"

#include <loomcxx/index.h>
#include <loomcxx/view.h>
#include <loomcxx/predicate.h>

// The VM packer and the inlined command programs use the same byte layout.
namespace t = loom::type;
namespace batch = fish::batch;

[[loom::inline]] t::index fish_prompt_rows() { return t::index{batch::prompt_rows}; }
[[loom::inline]] t::offset fish_delivery_offset() { return t::offset{batch::delivery_at()}; }
[[loom::inline]] t::offset fish_native_pcm_offset() { return t::offset{batch::pcm_at()}; }
[[loom::inline]] t::offset fish_playback_rows_offset() { return t::offset{batch::prediction_bytes()}; }
[[loom::inline]] t::index fish_prediction_quantum() { return t::index{batch::frames_per_chunk}; }
[[loom::inline]] t::index fish_batch_rows() { return t::index{batch::batch_rows()}; }
[[loom::inline]] t::index fish_batch_slots() { return t::index{batch::request_capacity}; }
[[loom::inline]] t::offset fish_span_offset() { return t::offset{batch::spans_at()}; }
[[loom::inline]] t::offset fish_member_offset() { return t::offset{batch::members_at()}; }
[[loom::inline]] t::offset fish_original_rows_offset() { return t::offset{batch::original_rows_at}; }
[[loom::inline]] t::offset fish_stages_offset() { return t::offset{batch::stages_at()}; }
[[loom::inline]] t::offset fish_options_offset() { return t::offset{batch::options_at()}; }
[[loom::inline]] t::offset fish_sampler_offset() { return t::offset{batch::seeds_at()}; }
[[loom::inline]] t::offset fish_codec_member_offset() { return t::offset{batch::dac_members_at()}; }
[[loom::inline]] t::offset fish_query_tiles_offset() { return t::offset{batch::query_tiles_at()}; }
[[loom::inline]] unsigned fish_code_origin() { return fish::state::codes_at / sizeof(unsigned short); }
[[loom::inline]] t::offset fish_row_offset() { return t::offset{batch::rows_at()}; }
[[loom::inline]] t::offset fish_current_offset(t::index capacity) {
  return t::offset{batch::rows_at()} + loom::index::scale(capacity, t::offset{batch::row_bytes});
}
[[loom::inline]] t::offset fish_successor_offset(t::index capacity) {
  return fish_current_offset(capacity) + loom::index::scale(capacity, t::offset{batch::label_bytes});
}

[[loom::inline]] t::offset fish_recurrent_history_offset() { return t::offset{fish::state::recurrent_matrix_bytes}; }
[[loom::inline]] t::offset fish_codec_attention_offset(t::index layer) {
  return t::offset{fish::state::codec_attention_at} + loom::index::scale(layer, t::offset{fish::state::codec_attention_stride});
}
[[loom::inline]] t::offset fish_codec_norm_offset(t::index layer) {
  return t::offset{fish::state::codec_norm_at} + loom::index::scale(layer, t::offset{fish::state::codec_norm_stride});
}
[[loom::inline]] t::offset fish_history_offset() { return t::offset{fish::state::recurrent_bytes}; }
[[loom::inline]] t::offset fish_upsample_history_offset() { return t::offset{fish::state::upsample_history_at}; }
[[loom::inline]] t::offset fish_cache_table_offset() { return t::offset{batch::cache_at()}; }
[[loom::inline]] unsigned long long fish_kv_planes() { return fish::state::kv_planes; }
[[loom::inline]] unsigned long long fish_batch_bytes() {
  return batch::rows_at() + static_cast<unsigned long long>(batch::batch_rows()) * batch::reference_tile_bytes;
}
[[loom::inline]] unsigned fish_reference_pcm_at() { return batch::rows_at() / sizeof(float); }
[[loom::inline]] unsigned long long fish_kv_bytes(unsigned long long positions) { return positions * fish::state::kv_position_bytes; }
[[loom::inline]] unsigned fish_stream_halfs() { return fish::state::stream_bytes / 2; }
[[loom::inline]] unsigned fish_stream_floats() { return fish::state::stream_bytes / 4; }
[[loom::inline]] t::offset fish_stream_stride() { return t::offset{fish::state::stream_bytes}; }
// A view beginning at a field in slot zero ends after that field in the last slot.
[[loom::inline]] t::index fish_stream_span(t::index row_bytes) {
  return t::index{batch::request_capacity - 1} * t::index{fish::state::stream_bytes} + row_bytes;
}
[[loom::inline]] unsigned long long fish_stream_bytes() { return fish::state::stream_bytes; }

[[loom::inline]] unsigned long long fish_playback_capacity() {
  constexpr unsigned immediate = batch::frames_per_chunk * batch::samples_per_frame;
  constexpr unsigned sustained = batch::waveform_frames * batch::samples_per_frame;
  constexpr unsigned capacity = audio::playback::max_count<fish::state::playback_hop>(immediate);
  // A native packet owns the output alone. Its PCM and one validity word per
  // 64 samples fit in the same readback reserved for variable-speed playback.
  static_assert(sustained + sustained / 64 <= capacity);
  return capacity;
}

// The layer number and position count fit in a native index. Scale only the
// resulting byte address to device width, including for caches above 4 GiB.
struct FishCachePlane {
  // Byte origin of this attention layer in the stream binding.
  t::offset origin;
  // Number of addressable rows per layer in this request.
  t::index positions;
};

[[loom::inline]] t::offset fish::batch::cache_origin(unsigned long long bytes) {
  loom::assume(loom::predicate::range(bytes, 0ULL, 0x7fffffffffffffffULL));
  t::offset origin{bytes};
  loom::assume(loom::predicate::multiple_of(origin, t::offset{16}));
  return origin;
}

[[loom::inline]] FishCachePlane fish_cache_plane(t::buffer<const unsigned long long> table, unsigned slot, unsigned layer) {
  const unsigned capacity = batch::request_capacity;
  loom::assume(slot < capacity);
  auto entries = loom::buffer::view<t::dynamic, 2>(table, t::offset{0}, {fish::batch::request_capacity});
  auto origin = fish::batch::cache_origin(entries[slot, 0]);
  unsigned positions = static_cast<unsigned>(entries[slot, 1]);
  return {origin + loom::index::scale(t::index{layer * positions}, t::offset{fish::state::kv_row_bytes}),
          t::index{positions}};
}
