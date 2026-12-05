// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

#include "program/audio/playback.h"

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
constexpr unsigned frames_per_chunk = 4;
constexpr unsigned code_bytes = books * sizeof(unsigned short);

// The VM plan and the initially uploaded GPU packet share this header.
// The GPU alone advances step and compacts its active row count.
constexpr unsigned steps_at = 16;
constexpr unsigned step_at = 20;
constexpr unsigned original_rows_at = 24;
// Each original request keeps its step limit as completed rows leave the batch.
constexpr unsigned limits_at = 32;
// Each GPU prediction first writes full labels. The following feedback table
// holds ten compact codes per original request and prediction step.
constexpr unsigned feedback_at = slots * label_bytes;
constexpr unsigned short end_code = 0xffff;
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
constexpr unsigned seeds_at = options_at + 64;
constexpr unsigned dac_members_at = seeds_at + 64;
constexpr unsigned queued_codes = dac_members_at + 64;
// PCM and prompt are different stages. A prompt uses the queued-code area
// for the first packed row of each 16-query attention tile. Starting a tile
// at each span boundary keeps attention reductions independent of its peers.
constexpr unsigned query_tile_rows = 16;
constexpr unsigned query_tiles = (prompt_rows + query_tile_rows - 1) / query_tile_rows + slots - 1;
constexpr unsigned query_tiles_at = queued_codes;
static_assert(query_tiles * sizeof(unsigned) <= slots * frames_per_chunk * code_bytes);
constexpr unsigned rows_at = queued_codes + slots * frames_per_chunk * code_bytes;
constexpr unsigned current_at(unsigned rows) { return rows_at + rows * row_bytes; }
constexpr unsigned next_at(unsigned rows) { return current_at(rows) + rows * label_bytes; }
constexpr unsigned prompt_bytes = next_at(prompt_rows) + prompt_rows * label_bytes;
constexpr unsigned prediction_bytes = next_at(slots);

}  // namespace fish::batch

// Persistent state at a completed teacher-forced row. Both attention towers
// use the same KV layout. Only the 30 gated-delta layers have recurrent state.
namespace fish::state {
constexpr unsigned context = 2048;
constexpr unsigned kv_planes = 10 + 4 + 9;
constexpr unsigned kv_row_bytes = 2 * 2 * 256 * 2;
constexpr unsigned kv_pitch = context * kv_row_bytes;
constexpr unsigned recurrent_at = kv_planes * kv_pitch;
constexpr unsigned recurrent_bytes = 30 * (32 * 128 * 128 + 3 * 8192) * sizeof(float);
// Model-owned numerical state precedes playback's bounded stream history.
constexpr unsigned playback_at = 171192640;
constexpr unsigned playback_hop = 512;
constexpr unsigned stream_bytes = playback_at + audio::playback::history_bytes<playback_hop>;
constexpr unsigned voice_bytes(unsigned prefix_rows) {
  return prefix_rows ? recurrent_bytes + kv_planes * prefix_rows * kv_row_bytes : 0;
}
}  // namespace fish::state
