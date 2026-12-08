// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/template.h>

namespace speech {

using Read = loom::type::buffer<const unsigned char>;
using Size = unsigned long long;

struct Member {
  // Index of this request in resident model state, independent of batch order.
  Size resident_row;
  // Byte origin of this request's work in the batch's concatenated offers.
  Size work_offset;
  // Number of bytes supplied by this request.
  Size work_length;
};

[[loom::symbol("speech.batch.size")]] Size size(Read directory);
// The caller supplies a selection ordinal strictly below the directory size.
[[loom::symbol("speech.batch.member")]] Member member(Read directory, Size ordinal);

// Both roots are borrowed for the duration of packing. Indexing a batch reads
// its directory in place; the model interprets the bytes of each offer.
struct Batch {
  // Selection order and the location of each offer.
  Read directory;
  // Concatenated model-defined request work.
  Read offers;

  Size size() const { return speech::size(directory); }
  Member operator[](Size ordinal) const { return member(directory, ordinal); }
};

// Context-aware batches append a request-sized range in the shared stream binding.
struct ContextMember {
  // Stable resident row owning the fixed state.
  Size resident_row;
  // Byte offset of this member's offer.
  Size work_offset;
  // Number of bytes in the offer.
  Size work_length;
  // 16-byte-aligned origin of this request's variable device state in this batch.
  Size state_offset;
  // Exact length requested during preparation.
  Size state_length;
};

[[loom::symbol("speech.batch.context_size")]] Size context_size(Read directory);
[[loom::symbol("speech.batch.context_member")]] ContextMember context_member(Read directory, Size ordinal);

struct ContextBatch {
  // Five little-endian 64-bit words per selected request.
  Read directory;
  // Concatenated offers in selection order.
  Read offers;

  Size size() const { return context_size(directory); }
  ContextMember operator[](Size ordinal) const { return context_member(directory, ordinal); }
};

struct PackedBatch {
  // VM bytes to upload before the model's stages execute.
  loom::type::buffer<unsigned char> payload;
  // VM bytes retained for stage selection and per-request completion.
  loom::type::buffer<unsigned char> plan;
};

// The model reads its prepared state and chooses its GPU packet layout. Both
// results may share storage. The service retains them through completion.
LOOM_TEMPLATE_DECL("speech.batch.pack")
PackedBatch pack(Read model, Batch batch);

LOOM_TEMPLATE_DECL("speech.batch.pack_context")
PackedBatch pack_context(Read model, ContextBatch batch);

}  // namespace speech
