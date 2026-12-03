// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch_layout.h"
#include "cohort.h"
#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <loomcxx/template.h>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Buffer = loom::type::buffer<unsigned char>;
namespace k = loom::kernel;
namespace state = fish::state;

LOOM_TEMPLATE_DECL("sequence.copy_prefix_planes")
void copy_planes(Index worker, Index workers, Index planes, Index chunks, Offset source_pitch,
                 Offset target_pitch, Offset source_origin, Offset target_origin, Buffer source, Buffer target);

namespace {
// Recurrent matrices and convolution tails occupy one contiguous range.
// KV planes have context-length pitch in the resident row and only prefix
// pitch in the voice. The sampler and the waveform codec start fresh.
[[loom::inline]] void transfer(Index worker, Index workers, unsigned rows, Offset stream_at,
                               Offset voice_at, Buffer stream, Buffer voice, bool saving) {
  Offset matrices = stream_at + Offset{state::recurrent_at};
  Offset stored_kv = voice_at + Offset{state::recurrent_bytes};
  Offset live_pitch = loom::index::scale(Index{rows}, Offset{state::kv_row_bytes});
  Index live_chunks{rows * (state::kv_row_bytes / 16)};
  if (saving) {
    copy_planes(worker, workers, Index{1}, Index{state::recurrent_bytes / 16}, Offset{0}, Offset{0},
                matrices, voice_at, stream, voice);
    copy_planes(worker, workers, Index{state::kv_planes}, live_chunks, Offset{state::kv_pitch}, live_pitch,
                stream_at, stored_kv, stream, voice);
  } else {
    copy_planes(worker, workers, Index{1}, Index{state::recurrent_bytes / 16}, Offset{0}, Offset{0},
                voice_at, matrices, voice, stream);
    copy_planes(worker, workers, Index{state::kv_planes}, live_chunks, live_pitch, Offset{state::kv_pitch},
                stored_kv, stream_at, voice, stream);
  }
}
}  // namespace

extern "C" [[loom::kernel(fish::rows_xy)]] void fish_voice_prefix(Buffer stream, Buffer voices, const fish::batch::VoiceTransfer* transfers) {
  const auto& transfer_row = transfers[k::workgroup::id.y];
  Offset stream_at = loom::index::scale(Index{transfer_row.stream_row}, Offset{state::stream_bytes});
  auto origin = transfer_row.voice_offset;
  loom::assume(loom::predicate::range(origin, 0ULL, 0x7fffffffffffffffULL));
  Offset voice_at{origin};
  unsigned worker = 64 * k::workgroup::id.x + k::workitem::id.x;
  transfer(Index{worker}, Index{64u * k::workgroup::count.x}, transfer_row.prefix_rows,
           stream_at, voice_at, stream, voices, transfer_row.save != 0);
}
