// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/kernel.h>
#include <loomcxx/scalar.h>

namespace {
enum Layout : unsigned { convolution, transpose, widen, widen_transpose, polyphase, centroid, matrix, tiled_convolution };
// Each row maps an original GGUF tensor slice to its resident filter layout.
struct Filter {
  // Length of the corresponding UTF-8 name in the concatenated name table.
  unsigned key_length;
  // First byte in the checkpoint tensor.
  unsigned tensor_offset;
  // First byte relative to the aligned payload after the filter table.
  unsigned input_offset;
  // First byte of the prepared filter in the resident bank.
  unsigned output_offset;
  // Input channels in the checkpoint tensor.
  unsigned inputs;
  // Output channels in the checkpoint tensor.
  unsigned outputs;
  // Temporal coefficients per input and output channel.
  unsigned taps;
  // Permutation and element type consumed by the inference kernel.
  Layout layout;
};
#define FISH_FILTER(key, skip, source, destination, ci, co, taps, layout) {sizeof(key) - 1, skip, source, destination, ci, co, taps, layout},
constexpr Filter waveform[] = {
#include "wave_filters.inc"
};
constexpr Filter encoder[] = {
#include "voice_filters.inc"
};
#undef FISH_FILTER

using Read = loom::type::buffer<const unsigned char>;
using Size = unsigned long long;
}
[[loom::import("weights", "input_buffer")]] Size fish_weight_table(Read table, Size alignment);
[[loom::import("weights", "input")]] Size fish_weight_input(unsigned source, Read names, Size position, Size length, Size within, Size bytes, Size alignment);

[[loom::inline]] unsigned fish_filter_count(bool voice) {
  return (voice ? sizeof(encoder) : sizeof(waveform)) / sizeof(Filter);
}

namespace {
template <unsigned N>
Size request_bank(const Filter (&bank)[N], Read names) {
  // Both tables are complete immutable roots. Stage the descriptors with
  // the weights so the same packing kernel can consume either bank.
  fish_weight_table(loom::buffer::root(reinterpret_cast<const unsigned char*>(&bank[0])), 64);
  Size at = 0;
  for (unsigned i = 0; i < N; ++i) {
    const Filter& f = bank[i];
    fish_weight_input(0, names, at, f.key_length, f.tensor_offset, Size(f.inputs) * f.outputs * f.taps * 2, 64);
    at += f.key_length;
  }
  // The rows are ordered by resident offset, including each alignment gap.
  const auto& last = bank[N - 1];
  Size elements = Size(last.inputs) * last.outputs * last.taps;
  unsigned width = last.layout == widen || last.layout == widen_transpose ? 4 : 2;
  return last.output_offset + elements * width;
}
}
Size fish_request_bank(unsigned voice) {
#define FISH_FILTER(key, skip, source, destination, ci, co, taps, layout) key
  if (voice) {
    auto names = loom::buffer::root(loom::buffer::constant(
#include "voice_filters.inc"
    ));
    return request_bank(encoder, names);
  } else {
    auto names = loom::buffer::root(loom::buffer::constant(
#include "wave_filters.inc"
    ));
    return request_bank(waveform, names);
  }
#undef FISH_FILTER
}

namespace {
namespace k = loom::kernel;
k::configuration prepare(unsigned count) {
  return {{4096 / count, count, 1}, {64, 1, 1}};
}
}

// Each filter receives independent workers. Staging starts with one descriptor
// per filter, followed by the first 64-byte-aligned source range.
extern "C" [[loom::kernel(prepare)]] void fish_pack_bank(const unsigned char* staging, unsigned char* resident) {
  const auto& f = reinterpret_cast<const Filter*>(staging)[k::workgroup::id.y];
  staging += (k::workgroup::count.y * sizeof(Filter) + 63) / 64 * 64;
  unsigned inputs = f.inputs, outputs = f.outputs, taps = f.taps;
  Layout layout = f.layout;
  const auto* input = reinterpret_cast<const _Float16*>(staging + f.input_offset);
  void* output = resident + f.output_offset;
  for (unsigned i = k::workgroup::id.x * 64 + k::workitem::id.x; i < inputs * outputs * taps; i += k::workgroup::count.x * 64) {
    if (layout == matrix) {
      static_cast<_Float16*>(output)[i] = input[i];
    } else if (layout == centroid) {
      unsigned row = i / 8 * 8;
      double squares = 0.0;
      for (unsigned j = 0; j < 8; ++j) {
        double value = double(input[row + j]);
        squares += value * value;
      }
      float inv = squares > 0.0 ? float(1.0 / loom::scalar::approximate::sqrtf(squares)) : 0.0f;
      static_cast<_Float16*>(output)[i] = static_cast<_Float16>(float(input[i]) * inv);
    } else if (layout == tiled_convolution || layout == polyphase) {
      // Each output owns 16 adjacent input coefficients in a reduction slab.
      // A polyphase column selects both the output channel and its time phase.
      unsigned phases = layout == polyphase ? taps / 2 : 1;
      unsigned columns = outputs * phases;
      unsigned slab_column = i / 16;
      unsigned row = (slab_column / columns) * 16 + i % 16;
      unsigned column = slab_column % columns;
      unsigned channel = row % inputs;
      unsigned tap = row / inputs;
      // Checkpoint upsamplers store the two causal taps in reverse order.
      unsigned source = layout == polyphase
          ? (channel * outputs + column % outputs) * taps + (1 - tap) * phases + column / outputs
          : (column * inputs + channel) * taps + tap;
      static_cast<_Float16*>(output)[i] = input[source];
    } else if (layout == widen) {
      static_cast<float*>(output)[i] = float(input[i]);
    } else {
      unsigned co = i % outputs;
      unsigned ci = i / outputs % inputs;
      unsigned tap = i / outputs / inputs;
      unsigned from = layout == transpose ? (ci * outputs + co) * taps + tap : (co * inputs + ci) * taps + tap;
      if (layout == widen_transpose) static_cast<float*>(output)[i] = float(input[from]);
      else static_cast<_Float16*>(output)[i] = input[from];
    }
  }
}
