// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#pragma once

namespace fish::batch {

// The fixed prefix is shared by reference encoding, prediction, and PCM.
// Prompt rows follow it as three contiguous arrays. A prediction omits the
// successor array, and the codec phases transfer only the fixed prefix.
constexpr unsigned slots = 4;
// All live requests share one prompt workspace and submission budget.
constexpr unsigned prompt_rows = 384;
constexpr unsigned row_bytes = 16;
constexpr unsigned words_per_label = 11;
constexpr unsigned label_bytes = words_per_label * 4;
constexpr unsigned frames_per_chunk = 4;
constexpr unsigned code_bytes = 20;

constexpr unsigned spans_at = 64;
constexpr unsigned members_at = spans_at + 64;
constexpr unsigned options_at = members_at + 64;
constexpr unsigned seeds_at = options_at + 64;
constexpr unsigned dac_members_at = seeds_at + 64;
constexpr unsigned queued_codes = dac_members_at + 64;
constexpr unsigned rows_at = queued_codes + slots * frames_per_chunk * code_bytes;
constexpr unsigned current_at(unsigned rows) { return rows_at + rows * row_bytes; }
constexpr unsigned next_at(unsigned rows) { return current_at(rows) + rows * label_bytes; }
constexpr unsigned prompt_bytes = next_at(prompt_rows) + prompt_rows * label_bytes;
constexpr unsigned prediction_bytes = next_at(slots);

}  // namespace fish::batch
