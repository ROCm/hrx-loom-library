// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once

#include <loomcxx/buffer.h>
#include <loomcxx/object.h>
#include <loomcxx/template.h>

namespace speech {

namespace runner {
struct [[loom::import("hal", "buffer")]] HalBuffer;
using Buffer = loom::ptr<HalBuffer>;
[[loom::import("runner", "execute_5")]]
unsigned long long execute(unsigned stage, Buffer work, Buffer request, Buffer conditioning, Buffer stream, Buffer output);
[[loom::import("runner", "feedback")]]
unsigned long long feedback(unsigned slot, Buffer source, unsigned long long origin, unsigned long long length);
}  // namespace runner

// The service lends the same five bindings to every stage in this batch.
// A model selects its registered stages and which output bytes to read back.
// The runner orders the submissions and joins feedback before completion.
class Execution {
 public:
  Execution() = delete;

  void dispatch(unsigned stage) const { runner::execute(stage, work, request, conditioning, stream, output); }
  void feedback(unsigned long long origin, unsigned long long length) const { runner::feedback(0, output, origin, length); }

 private:
  // The batch payload uploaded by the service.
  runner::Buffer work;
  // Per-request input storage.
  runner::Buffer request;
  // Shared model data and any resident speaker checkpoints.
  runner::Buffer conditioning;
  // Persistent model state for the selected requests.
  runner::Buffer stream;
  // Device destination for the batch's result and feedback ranges.
  runner::Buffer output;
};

LOOM_TEMPLATE_DECL("speech.forward")
void forward(loom::type::buffer<const unsigned char> plan, Execution execution);

}  // namespace speech
