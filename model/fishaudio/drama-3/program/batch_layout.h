// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/audio/playback.h"
#include <loomcxx/index.h>

namespace fish::batch {

// The fixed prefix is shared by reference encoding, prediction, and PCM.
// Prompt rows follow it as three contiguous arrays. A prediction omits the
// successor array, and the codec phases transfer only the fixed prefix.
constexpr unsigned slots = 4;
// All live requests share one prompt workspace and submission budget.
constexpr unsigned prompt_rows = 384;
constexpr unsigned row_bytes = 16;
constexpr unsigned books = 10;
constexpr unsigned words_per_label = 1 + books;
constexpr unsigned label_bytes = words_per_label * 4;
// Prediction returns to the scheduler after at most this many frames.
constexpr unsigned frames_per_chunk = 4;
// The waveform can consume several previously accepted prediction batches.
constexpr unsigned waveform_frames = 16;
constexpr unsigned code_bytes = books * sizeof(unsigned short);

// The VM plan and the initially uploaded GPU packet share this header.
// The GPU alone advances step and compacts its active row count.
constexpr unsigned steps_at = 16;
constexpr unsigned step_at = 20;
constexpr unsigned original_rows_at = 24;
// Each original request keeps its step limit as completed rows leave the batch.
constexpr unsigned limits_at = 32;
// Accepted frames per original row, including rows that already emitted EOS.
constexpr unsigned accepted_counts_at = limits_at + slots * sizeof(unsigned);
constexpr unsigned end_token = 248046;
constexpr unsigned spans_at = 64;
// A prefix transfer shares the 16-byte span record used by the other stages.
// Each active stream addresses its own checkpoint in the bound arena.
struct VoiceTransfer {
  // Byte origin of the checkpoint in the voice arena.
  unsigned long long voice_offset;
  // Resident stream row containing the full recurrent and KV state.
  unsigned short stream_row;
  // Nonzero copies from the stream into its checkpoint.
  unsigned short save;
  // Number of populated rows in each packed KV plane.
  unsigned prefix_rows;
};
static_assert(sizeof(VoiceTransfer) == 16);
constexpr unsigned members_at = spans_at + 64;
constexpr unsigned options_at = members_at + 64;
// The host plan uses the padding after the cohort members for the model's
// stage ordinals, indexed by their speech role. Device kernels only read members.
constexpr unsigned stages_at = members_at + slots * sizeof(unsigned);
constexpr unsigned stage_count = 9;
static_assert(stages_at + stage_count * sizeof(unsigned) <= options_at);
constexpr unsigned seeds_at = options_at + 64;
constexpr unsigned dac_members_at = seeds_at + 64;
// A prompt records the first packed row of each 16-query tile. Starting a tile
// at each span boundary keeps attention reductions independent of its peers.
constexpr unsigned query_tile_rows = 16;
constexpr unsigned query_tiles = (prompt_rows + query_tile_rows - 1) / query_tile_rows + slots - 1;
constexpr unsigned query_tiles_at = dac_members_at + 64;
// The DAC reads two words per original ordinal. The remaining words before
// the prompt tile table describe this batch's contiguous completion.
constexpr unsigned delivery_at = dac_members_at + slots * 2 * sizeof(unsigned);
struct Delivery {
  // One, four, or sixteen acoustic frames per waveform row.
  unsigned width;
  // Nonzero when rows carry a playback plan after the prediction workspace.
  unsigned playback;
  // Size of each completion record, including any requested acoustic codes.
  unsigned record_bytes;
  // Byte origin of the contiguous readback in the device output.
  unsigned origin;
  // Number of bytes covering every completion record and its PCM.
  unsigned length;
  // Bit for each original ordinal whose caller requested a portable take.
  unsigned take_mask;
};
static_assert(sizeof(Delivery) <= query_tiles_at - delivery_at);
// A result begins with the accepted frame count and delivered sample count.
constexpr unsigned result_header = 2 * sizeof(unsigned);
constexpr unsigned max_result = result_header + frames_per_chunk * code_bytes;
// The predictor writes compact metadata immediately before native or processed
// PCM. The constant native origin keeps the DAC's output binding direct.
constexpr unsigned pcm_at = (slots * max_result + 63u) & ~63u;
constexpr unsigned samples_per_frame = 2048;
// PCM tile processed per reference-encoder submission.
constexpr unsigned reference_tile_bytes = 16 * samples_per_frame * sizeof(float);

// Per-resident-row cache locations, refreshed when the service packs a batch.
constexpr unsigned cache_at = (query_tiles_at + query_tiles * sizeof(unsigned) + 15u) & ~15u;
struct Cache {
  // Byte origin in the shared stream binding.
  unsigned long long offset;
  // Number of positions in each contiguous attention plane.
  unsigned long long positions;
};
// Decode the service-provided alignment and address width at the packet boundary.
loom::type::offset cache_origin(unsigned long long bytes);
constexpr unsigned rows_at = cache_at + slots * sizeof(Cache);

// A prediction publishes a packet once. Prediction and waveform consumers
// address it by its chronological frame and resident stream across cohort cuts.
constexpr unsigned code_index(unsigned slot, unsigned frame, unsigned stride) {
  return slot * stride + (frame % waveform_frames) * books;
}
constexpr unsigned current_at(unsigned rows) { return rows_at + rows * row_bytes; }
constexpr unsigned next_at(unsigned rows) { return current_at(rows) + rows * label_bytes; }
constexpr unsigned prompt_bytes = next_at(prompt_rows) + prompt_rows * label_bytes;
constexpr unsigned prediction_bytes = next_at(slots);

}  // namespace fish::batch

// Persistent state at a completed teacher-forced row. Both attention towers
// use the same KV layout. Only the 30 gated-delta layers have recurrent state.
namespace fish::state {
constexpr unsigned kv_planes = 10 + 4 + 9;
constexpr unsigned kv_row_bytes = 2 * 2 * 256 * 2;
constexpr unsigned kv_position_bytes = kv_planes * kv_row_bytes;
constexpr unsigned recurrent_layers = 30;
constexpr unsigned recurrent_matrix_bytes = recurrent_layers * 32 * 128 * 128 * sizeof(float);
constexpr unsigned recurrent_bytes = recurrent_matrix_bytes + recurrent_layers * 3 * 8192 * sizeof(float);
// The sampler retains sixteen recent semantic IDs. The decoder's eight
// attention layers each retain 127 keys and values of width 1024.
constexpr unsigned codec_attention_at = recurrent_bytes + 16 * sizeof(unsigned);
constexpr unsigned codec_attention_stride = 2 * 127 * 1024 * sizeof(float);
// Each of the three decoder projections retains six 1024-channel inputs.
constexpr unsigned codec_norm_at = codec_attention_at + 8 * codec_attention_stride;
constexpr unsigned codec_norm_stride = 6 * 1024 * sizeof(float);
// The first upsampler reads F32. The subsequent matrix filters consume F16
// windows at 768, 384, 192, and 96 channels. Each stage retains 6, 18, and
// 54 frames for its dilated filters and one for the next upsampler, if any.
constexpr unsigned upsample_history_at = codec_norm_at + 3 * codec_norm_stride;
constexpr unsigned packed_filters_at = upsample_history_at + 1536 * sizeof(float);
constexpr unsigned filter_samples = (768 + 384 + 192 + 96) * (6 + 18 + 54) + (768 + 384 + 192);
constexpr unsigned pcm_history_at = packed_filters_at + filter_samples * sizeof(_Float16);
// The seven-tap PCM head reads the last six frames at full precision.
constexpr unsigned playback_at = pcm_history_at + 6 * 96 * sizeof(float);
constexpr unsigned playback_hop = 512;
constexpr unsigned codes_at = playback_at + audio::playback::history_bytes<playback_hop>;
constexpr unsigned stream_bytes = (codes_at + batch::waveform_frames * batch::code_bytes + 63u) & ~63u;
constexpr unsigned long long voice_bytes(unsigned prefix_rows) {
  return prefix_rows ? recurrent_bytes + static_cast<unsigned long long>(prefix_rows) * kv_position_bytes : 0;
}
}  // namespace fish::state
