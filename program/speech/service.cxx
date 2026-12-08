// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "batch.h"
#include "execution.h"

// Models using this entry retain their registered stage choices in model state.
speech::PackedBatch speech_prepare_batch_v3(speech::Read model, speech::Read, speech::Batch batch) {
  return speech::pack(model, batch);
}

void speech_generate_v3(loom::type::buffer<const unsigned char> plan, speech::Execution execution) {
  speech::forward(plan, execution);
}

speech::PackedBatch speech_prepare_batch_v4(speech::Read model, speech::Read, speech::ContextBatch batch) {
  return speech::pack_context(model, batch);
}

void speech_generate_v4(speech::Read plan, speech::Execution execution) {
  speech::forward(plan, execution);
}

speech::PackedBatch speech_prepare_batch_v5(speech::Read model, speech::Read, speech::ContextBatch batch) {
  return speech::pack_context(model, batch);
}

void speech_generate_v5(speech::Read plan, speech::Execution execution) {
  speech::forward(plan, execution);
}
