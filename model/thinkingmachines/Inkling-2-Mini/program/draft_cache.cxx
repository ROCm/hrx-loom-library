// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "draft_block.h"

#include <loomcxx/math.h>

#include "motif/tensor/head_pair.h"

using namespace inkling::draft;
namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;

// round(2^64 * theta^(-i/64) / (2*pi)), with the trained theta = 1,000,000.
// Unsigned multiplication reduces the phase modulo one turn before converting
// to F32. The final supported token (1,048,575) still has sub-microradian error.
constexpr Word64 turns[half_head] = {
  0x28be60db9391054aull, 0x20d53d2925f67455ull, 0x1a754bcdf1528959ull, 0x1552352f8941b08dull,
  0x112e743e936615eeull, 0x0dd875b948b28eadull, 0x0b28467931a8dd3dull, 0x08fdb50634ad64e9ull,
  0x073ed00d7f5d2561ull, 0x05d6afb33f733a7bull, 0x04b47b368f3b0d41ull, 0x03ca9f315c34f772ull,
  0x030e2b042f8045f4ull, 0x02764dd2da302666ull, 0x01fbecf10dbdd0deull, 0x01994ece8966ef84ull,
  0x0149d66800919d8cull, 0x0109cc07b015a4ebull, 0x00d630c00191eafbull, 0x00ac9a8b11cb9296ull,
  0x008b176173e0158cull, 0x007015edf6892b10ull, 0x005a52c769d29a9full, 0x0048c94f8f79e94eull,
  0x003aa782077acd6full, 0x002f442137d117bbull, 0x002616cb87806cceull, 0x001eb19a1cf78363ull,
  0x0018bbfcb87996fdull, 0x0013ee9518d1aadcull, 0x00100fe04cd6d8faull, 0x000cf185f65ff0feull,
  0x000a6e2d468c2d51ull, 0x000867bdbcb5c01eull, 0x0006c5f6bbe3aaa2ull, 0x0005754d1a81587full,
  0x000466011629d480ull, 0x00038b61b8a6110aull, 0x0002db34db71109bull, 0x00024d3cad9ee4b5ull,
  0x0001dad5016848ffull, 0x00017ea3c3643613ull, 0x00013458e2f59024ull, 0x0000f87aac61553dull,
  0x0000c83c2a081074ull, 0x0000a15b9a548735ull, 0x0000820768b7bde8ull, 0x000068c8660680c0ull,
  0x000054703b647f64ull, 0x0000440b458d556aull, 0x000036d52f1b06a3ull, 0x00002c2fc14c3c4eull,
  0x0000239b7d4cc4a1ull, 0x00001cb1a55dd54bull, 0x0000171f6e711b4aull, 0x000012a220a7cd4aull,
  0x00000f03f853d5b6ull, 0x00000c19a21a93bcull, 0x000009c0341a7f16ull, 0x000007db8bce124full,
  0x00000654fd1ccb29ull, 0x0000051a42d73feaull, 0x0000041ca3eab5faull, 0x00000350430ff7cbull,
};

LOOM_INLINE static Phase rotary_phase(unsigned position, unsigned component) {
  Word64 fraction = turns[component] * Word64(position);
  unsigned high = static_cast<unsigned>(fraction >> 32);
  // Signed half turns in [-2^31, 2^31) times 2*pi/2^32.
  float angle = float(__builtin_bit_cast(int, high)) * 1.4629180792671596e-9f;
  return Phase{approximate::cosf(angle), approximate::sinf(angle)};
}

// The target epoch supplies (slot, logical position, span start, span end).
// The fifth 64-bit origin for a slot is the byte offset of its u32 page map.
[[loom::kernel(row_grid<1, half_head>)]] void inkling_draft_positions(const unsigned* epoch, const unsigned* coordinates, const Word64* origins, Phase* phases, unsigned* destinations) {
  unsigned component = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    unsigned slot = coordinates[4 * row];
    unsigned position = coordinates[4 * row + 1];
    phases[Size(row) * half_head + component] = rotary_phase(position, component);
    if (component == 0) {
      const unsigned* pages = reinterpret_cast<const unsigned*>(origins);
      Size table_start = Size(origins[Size(slot) * 5 + 4]) / sizeof(unsigned);
      unsigned page = pages[table_start + position / page_tokens];
      destinations[row] = page * page_tokens + position % page_tokens;
    }
  }
}

// Hypothetical rows share the accepted prefix's rotary coordinate system.
[[loom::kernel(row_grid<1, half_head>)]] void inkling_draft_block_phases(const unsigned* epoch, const unsigned* lengths, Phase* phases) {
  unsigned component = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    unsigned position = lengths[row / block_rows] + row % block_rows;
    phases[Size(row) * half_head + component] = rotary_phase(position, component);
  }
}

// The trained graph rounds the normalized head to BF16 before applying rotary.
LOOM_INLINE static void rotate_head(const BFloat* input, const float* gamma, Phase phase, unsigned component, BFloat* output) {
  float left = float(input[component]);
  float right = float(input[component + half_head]);
  float gain = normalization::rms_inverse_pair(left, right, 1.0f / float(head_width), 1.e-6f);
  left = float(BFloat(left * gain * gamma[component]));
  right = float(BFloat(right * gain * gamma[component + half_head]));
  auto rotated = attention::rotate_pair(left, right, phase[0], phase[1]);
  output[component] = BFloat(rotated[0]);
  output[component + half_head] = BFloat(rotated[1]);
}

// Publish committed target rows into the trained drafter's history. At the
// first append to a fork, its reader still points to the parent snapshot.
[[loom::kernel(row_grid<kv_heads, half_head>)]] void inkling_draft_store_context(const unsigned* epoch, bool paged, unsigned field, unsigned stride, const unsigned* destinations, const unsigned* coordinates, const Word64* origins, const Phase* phases, const BFloat* projected, const float* gamma, BFloat* cache) {
  unsigned component = kernel::workitem::id.x;
  for (unsigned work = kernel::workgroup::id.x; work < epoch[0] * kv_heads; work += unsigned(kernel::workgroup::count.x)) {
    unsigned row = work / kv_heads;
    unsigned head = work % kv_heads;
    Size destination;
    if (paged) {
      destination = paged_key_word(destinations[row], field, stride, head);
    } else {
      const unsigned* coordinate = coordinates + Size(row) * 4;
      const Word64* origin = origins + Size(coordinate[0]) * 5;
      unsigned position = coordinate[1];
      unsigned end = coordinate[3];
      unsigned first_retained = end > history_slots ? end - history_slots : 0;
      Size writer = Size(origin[1]) / sizeof(BFloat);
      if (row == coordinate[2] && Word64(position) == origin[3] && origin[0] != origin[1]) {
        Size reader = Size(origin[0]) / sizeof(BFloat);
        unsigned first_visible = position > sliding_window ? position - sliding_window : 0;
        unsigned begin = first_visible > first_retained ? first_visible : first_retained;
        for (unsigned prior = begin; prior < position; ++prior) {
          Size at = sliding_key_word(prior, field, stride, head) + component;
          [[loom::unroll]] for (unsigned part = 0; part < 4; ++part) {
            cache[writer + at + part * half_head] = cache[reader + at + part * half_head];
          }
        }
      }
      // A prompt packet can wrap the ring twice. Only its final owner writes each slot.
      if (position < first_retained) continue;
      destination = writer + sliding_key_word(position, field, stride, head);
    }
    const BFloat* key = projected + Size(row) * (2 * kv_width) + head * head_width;
    BFloat* output = cache + destination;
    rotate_head(key, gamma, phases[Size(row) * half_head + component], component, output);
    unsigned value = paged ? kv_width : head_width;
    output[value + component] = key[kv_width + component];
    output[value + component + half_head] = key[kv_width + component + half_head];
  }
}

[[loom::kernel(row_grid<query_heads + kv_heads, half_head>)]] void inkling_draft_qk_rotary(const unsigned* epoch, const Phase* phases, const BFloat* query, const BFloat* kv, const float* query_gamma, const float* key_gamma, BFloat* rotated_query, BFloat* rotated_key) {
  constexpr unsigned heads_per_row = query_heads + kv_heads;
  unsigned component = kernel::workitem::id.x;
  for (unsigned work = kernel::workgroup::id.x; work < epoch[0] * heads_per_row; work += unsigned(kernel::workgroup::count.x)) {
    unsigned row = work / heads_per_row;
    unsigned role = work % heads_per_row;
    bool is_query = role < query_heads;
    unsigned head = is_query ? role : role - query_heads;
    Size input_at = (Size(row) * (is_query ? query_heads : 2 * kv_heads) + head) * head_width;
    Size output_at = (Size(row) * (is_query ? query_heads : kv_heads) + head) * head_width;
    rotate_head((is_query ? query : kv) + input_at, is_query ? query_gamma : key_gamma,
                phases[Size(row) * half_head + component], component,
                (is_query ? rotated_query : rotated_key) + output_at);
  }
}
