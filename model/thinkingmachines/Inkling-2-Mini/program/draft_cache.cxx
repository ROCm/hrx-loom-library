// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <stdfloat>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using BFloat = std::bfloat16_t;
using Index = loom::type::index;
using Size = __SIZE_TYPE__;
using Word64 = unsigned long long;
using Phase = float __attribute__((ext_vector_type(2)));

constexpr unsigned head_width = 128;
constexpr unsigned pairs = head_width / 2;
constexpr unsigned heads = 8;
constexpr unsigned channels = heads * head_width;
constexpr unsigned page_tokens = 16;

// round(2^64 * theta^(-i/64) / (2*pi)), with the trained theta = 1,000,000.
// Unsigned multiplication reduces the phase modulo one turn before converting
// to F32. The final supported token (1,048,575) still has sub-microradian error.
constexpr Word64 turns[pairs] = {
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

template <unsigned groups_per_row>
static kernel::configuration cache_grid(Index live_rows, unsigned compute_units) {
  unsigned groups = unsigned(static_cast<long long>(live_rows)) * groups_per_row;
  unsigned budget = 8 * compute_units;
  return {{groups < budget ? groups : budget, 1, 1}, {pairs, 1, 1}};
}

// The target epoch supplies (slot, logical position, span start, span end).
// The fifth 64-bit origin for a slot is the byte offset of its u32 page map.
[[loom::kernel(cache_grid<1>)]] void inkling_draft_positions(const unsigned* epoch, const unsigned* coordinates, const Word64* origins, Phase* phases, unsigned* destinations) {
  unsigned component = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < epoch[0]; row += unsigned(kernel::workgroup::count.x)) {
    unsigned slot = coordinates[4 * row];
    unsigned position = coordinates[4 * row + 1];
    Word64 fraction = turns[component] * Word64(position);
    unsigned high = static_cast<unsigned>(fraction >> 32);
    // Signed half turns in [-2^31, 2^31) times 2*pi/2^32.
    float angle = float(__builtin_bit_cast(int, high)) * 1.4629180792671596e-9f;
    phases[Size(row) * pairs + component] = Phase{approximate::cosf(angle), approximate::sinf(angle)};
    if (component == 0) {
      const unsigned* pages = reinterpret_cast<const unsigned*>(origins);
      Size table_start = Size(origins[Size(slot) * 5 + 4]) / sizeof(unsigned);
      unsigned page = pages[table_start + position / page_tokens];
      destinations[row] = page * page_tokens + position % page_tokens;
    }
  }
}

// Each workgroup normalizes one key head. The trained graph rounds that
// normalization to BF16 before rotary, then publishes a second BF16 result.
// Values retain the projection bits. The caller supplies the draft plane's
// base and the physical token stride in BF16 elements.
[[loom::kernel(cache_grid<heads>)]] void inkling_draft_store_context(const unsigned* epoch, unsigned layer, unsigned token_stride, const unsigned* destinations, const Phase* phases, const BFloat* projected, const float* gamma, BFloat* cache) {
  unsigned component = kernel::workitem::id.x;
  for (unsigned work = kernel::workgroup::id.x; work < epoch[0] * heads; work += unsigned(kernel::workgroup::count.x)) {
    unsigned row = work / heads;
    unsigned head = work % heads;
    const BFloat* key = projected + Size(row) * (2 * channels) + head * head_width;
    float left = float(key[component]);
    float right = float(key[component + pairs]);
    float squares = kernel::workgroup::reduce::addf(left * left + right * right);
    float inv_rms = approximate::rsqrtf(squares / float(head_width) + 1.e-6f);
    left = float(BFloat(left * inv_rms * gamma[component]));
    right = float(BFloat(right * inv_rms * gamma[component + pairs]));
    Phase phase = phases[Size(row) * pairs + component];
    BFloat* output = cache + Size(destinations[row]) * token_stride + layer * (2 * channels) + head * head_width;
    output[component] = BFloat(left * phase[0] - right * phase[1]);
    output[component + pairs] = BFloat(right * phase[0] + left * phase[1]);
    output[channels + component] = key[channels + component];
    output[channels + component + pairs] = key[channels + component + pairs];
  }
}
