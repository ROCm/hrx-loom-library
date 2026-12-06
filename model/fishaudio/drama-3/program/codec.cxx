// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

// Causal Fish DAC, using frame-major, channel-contiguous activations. The
// caller groups live requests for one chunk and supplies one (resident row,
// absolute acoustic frame) pair per packed row. State belongs to the resident
// row. Reusing one at frame zero does not require clearing its old contents.
#include "batch_layout.h"
#include "cohort.h"
#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/scalar.h>
#include <loomcxx/template.h>

namespace kernel = loom::kernel;
namespace math = loom::scalar;
using Buffer = loom::type::buffer<unsigned char>;
using Index = loom::type::index;
using Offset = loom::type::offset;

LOOM_TEMPLATE_DECL("audio.publish_history")
void publish_history(Index worker, Index workers, Index frames, Index capacity, Index lanes, Index lane,
                     Index first_slot, Buffer input, Offset input_origin, Buffer history, Offset history_origin);

LOOM_TEMPLATE_DECL("audio.pcm16.store")
unsigned short store_pcm(float sample, Buffer output, Offset origin, Index samples, Index element);

LOOM_TEMPLATE_DECL("audio.pcm16.finish_tile")
void finish_pcm_tile(unsigned short status, Buffer output, Offset origin, Index samples, Index tile);

namespace {

constexpr unsigned group_size = 64;
constexpr unsigned channels = 1024;
constexpr unsigned head_size = 64;

[[loom::inline]] unsigned channel_id() {
  return kernel::workgroup::id.x * group_size + kernel::workitem::id.x;
}

// Neighboring time groups use the same 64 output channels and the same phase
// of the filter. Each phase produces one sample per input frame.
static inline fish::Configuration upsample_grid(unsigned rows, unsigned frames, unsigned outputs, unsigned phases) {
  unsigned columns = outputs / group_size + (outputs % group_size != 0);
  unsigned planes = rows * phases;
  unsigned groups = fish::bounded(frames, columns * planes);
  // A panel with live samples needs one group even if the planes exhaust the budget.
  if (frames && !groups) groups = 1;
  return {{groups, columns, planes}, {group_size, 1, 1}};
}

// The ring stores the preceding input frames. The read and publish operations
// are separate dispatches because time workgroups may still read the old tail.
// slot_stride is the resident spacing in F32 elements, including other state.
template<bool Transpose, bool Depthwise>
[[loom::inline]] void convolution(const float* input, const _Float16* weights, const float* bias, const unsigned* members, const float* history, float* output, unsigned frames, unsigned inputs, unsigned outputs, unsigned taps, unsigned spacing, unsigned has_bias, unsigned retained, unsigned input_rate, unsigned slot_stride) {
  unsigned channel = Transpose ? unsigned(kernel::workgroup::id.y) * group_size + unsigned(kernel::workitem::id.x) : channel_id();
  if (channel >= outputs) return;
  unsigned plane = kernel::workgroup::id.z;
  unsigned packed = Transpose ? plane / spacing : plane;
  unsigned phase = Transpose ? plane % spacing : 0;
  unsigned position = members[2 * packed + 1] * input_rate;
  unsigned output_frames = Transpose ? frames * spacing : frames;
  unsigned first = Transpose ? unsigned(kernel::workgroup::id.x) : unsigned(kernel::workgroup::id.y);
  unsigned step = Transpose ? unsigned(kernel::workgroup::count.x) : unsigned(kernel::workgroup::count.y);
  for (unsigned frame = first; frame < frames; frame += step) {
    float sum = 0.0f;
    int source_frame = int(frame);
    for (unsigned tap = phase; tap < taps; tap += Transpose ? spacing : 1) {
      int source = Transpose ? source_frame : int(frame) - int((taps - 1 - tap) * spacing);
      if (source >= 0 || (retained && unsigned(-source) <= position)) {
        const float* samples = source >= 0 ? input : history + members[2 * packed] * slot_stride;
        unsigned row = source >= 0 ? packed * frames + unsigned(source)
                                   : (position - unsigned(-source)) % retained;
        if (Depthwise) {
          sum += samples[row * inputs + channel] * float(weights[tap * outputs + channel]);
        } else {
          const float* activation = samples + row * inputs;
          // The prepared bank fits in 32-bit element indices. Lanes read
          // adjacent outputs and accumulate their input channels in order.
          unsigned first_weight = tap * inputs * outputs + channel;
          constexpr unsigned panel = 16;
          unsigned full = inputs / panel * panel;
          for (unsigned base = 0; base < full; base += panel) {
            [[loom::unroll, loom::schedule("interleaved")]] for (unsigned i = 0; i < panel; ++i) {
              sum += activation[base + i] * float(weights[first_weight + (base + i) * outputs]);
            }
          }
          for (unsigned k = full; k < inputs; ++k) {
            sum += activation[k] * float(weights[first_weight + k * outputs]);
          }
        }
      }
      if (Transpose) --source_frame;
    }
    unsigned time = Transpose ? frame * spacing + phase : frame;
    output[(packed * output_frames + time) * outputs + channel] = has_bias ? sum + bias[channel] : sum;
  }
}

}  // namespace

#define FISH_KERNEL extern "C" [[loom::kernel(fish::filter_grid), loom::fastmath]]

// Packed weights are [tap, input, output], with the output channel contiguous
// across lanes. The depthwise bank has one weight per tap and channel.
#define FISH_CONVOLUTION(name, grid, transpose, depthwise) \
  extern "C" [[loom::kernel(grid), loom::fastmath]] void name(const float* input, const _Float16* weights, const float* bias, const unsigned* members, const float* history, float* output, unsigned frames, unsigned inputs, unsigned outputs, unsigned taps, unsigned spacing, unsigned has_bias, unsigned retained, unsigned input_rate, unsigned slot_stride) { \
    convolution<transpose, depthwise>(input, weights, bias, members, history, output, frames, inputs, outputs, taps, spacing, has_bias, retained, input_rate, slot_stride); \
  }
FISH_CONVOLUTION(dac_conv, fish::filter_grid, false, false)
FISH_CONVOLUTION(dac_up, upsample_grid, true, false)
FISH_CONVOLUTION(dac_depthwise, fish::filter_grid, false, true)
#undef FISH_CONVOLUTION

// Publish at most one full ring. Each destination is written by exactly one
// invocation. The same operation maintains convolution tails and attention KV.
FISH_KERNEL void dac_remember(Buffer input, const unsigned* members, Buffer history, unsigned frames, unsigned width, unsigned retained, unsigned input_rate, unsigned slot_stride) {
  unsigned channel = channel_id();
  if (channel >= width || !retained) return;
  unsigned packed = kernel::workgroup::id.z;
  unsigned position = members[2 * packed + 1] * input_rate;
  unsigned count = frames < retained ? frames : retained;
  unsigned first_slot = (position + (frames - count)) % retained;
  Offset input_origin{packed * frames * width * sizeof(float)};
  Offset history_origin{members[2 * packed] * slot_stride * sizeof(float)};
  publish_history(Index{unsigned(kernel::workgroup::id.y)}, Index{unsigned(kernel::workgroup::count.y)}, Index{frames}, Index{retained},
                  Index{width}, Index{channel}, Index{first_slot}, input, input_origin, history, history_origin);
}

// The waveform head maps consecutive times to neighboring lanes. A workgroup
// reads each 96-channel input frame once for seven overlapping output windows.
// Padding the shared row by one float places adjacent times in different banks.
namespace {
constexpr unsigned pcm_channels = 96;
constexpr unsigned pcm_taps = 7;
constexpr unsigned pcm_history = pcm_taps - 1;
constexpr unsigned pcm_pitch = pcm_channels + 1;

static inline fish::Configuration pcm_grid(unsigned rows, unsigned frames) {
  return {{fish::bounded((frames + group_size - 1) / group_size, rows), rows, 1}, {group_size, 1, 1}};
}

[[loom::inline]] float pcm_sample(const float* window, const _Float16* weights, unsigned first_tap) {
  float sum = 0.0f;
  for (unsigned tap = first_tap; tap < pcm_taps; ++tap) {
    for (unsigned channel = 0; channel < pcm_channels; ++channel) {
      sum += window[tap * pcm_pitch + channel] * float(weights[tap * pcm_channels + channel]);
    }
  }
  return sum;
}
}  // namespace

extern "C" [[loom::kernel(pcm_grid), loom::fastmath]] void fish_pcm(const float* input, const _Float16* weights, const float* bias, const unsigned* members, const float* history, Buffer output, unsigned frames, unsigned input_rate, unsigned slot_stride) {
  LOOM_WORKGROUP float window[(group_size + pcm_history) * pcm_pitch];
  unsigned row = kernel::workgroup::id.y;
  unsigned lane = kernel::workitem::id.x;
  Offset output_origin{row * (frames + (frames + group_size - 1) / group_size) * sizeof(short)};
  unsigned position = members[2 * row + 1] * input_rate;
  unsigned slot = members[2 * row];
  for (unsigned first = kernel::workgroup::id.x * group_size; first < frames; first += kernel::workgroup::count.x * group_size) {
    unsigned count = frames - first < group_size ? frames - first : group_size;
    for (unsigned t = 0; t < group_size + pcm_history; ++t) {
      if (t >= count + pcm_history) break;
      unsigned source = first + t;
      for (unsigned c = lane; c < pcm_channels; c += group_size) {
        float value = 0.0f;
        if (source >= pcm_history) {
          value = input[(row * frames + source - pcm_history) * pcm_channels + c];
        } else if (position >= pcm_history - source) {
          unsigned previous = (position - (pcm_history - source)) % pcm_history;
          value = history[slot * slot_stride + previous * pcm_channels + c];
        }
        window[t * pcm_pitch + c] = value;
      }
    }
    kernel::workgroup::barrier();
    unsigned short status = 0;
    if (lane < count) {
      unsigned available = position + first + lane;
      unsigned first_tap = available < pcm_history ? pcm_history - available : 0;
      float sample = pcm_sample(window + lane * pcm_pitch, weights, first_tap);
      status = store_pcm(math::tanhf(sample + bias[0]), output, output_origin, Index{frames}, Index{first + lane});
    }
    finish_pcm_tile(status, output, output_origin, Index{frames}, Index{first / group_size});
  }
}

enum class Activation : unsigned { snake, add, layer_scale, gated_silu, gelu };

extern "C" [[loom::kernel(fish::linear_grid), loom::fastmath]] void dac_point(const float* input, const float* parameter, const float* residual, float* output, const unsigned* cohort, unsigned elements_per_row, unsigned width, Activation op) {
  unsigned count = cohort[0] * elements_per_row;
  for (unsigned i = channel_id(); i < count; i += group_size * kernel::workgroup::count.x) {
    float value = input[i];
    switch (op) {
      case Activation::snake: {
        float alpha = parameter[i % width];
        float sine = math::sinf(alpha * value);
        output[i] = value + sine * sine / alpha;
        break;
      }
      case Activation::add: output[i] = value + parameter[i]; break;
      case Activation::layer_scale: output[i] = value * parameter[i % width] + residual[i]; break;
      case Activation::gated_silu: output[i] = value / (1.0f + math::expf(-value)) * parameter[i]; break;
      case Activation::gelu: output[i] = 0.5f * value * (1.0f + math::erff(value * 0.7071067811865475f)); break;
    }
  }
}

namespace {
[[loom::inline]] float group_sum(float term, float* terms) {
  unsigned lane = kernel::workitem::id.x;
  terms[lane] = term;
  kernel::workgroup::barrier();
  for (unsigned step = group_size / 2; step; step >>= 1) {
    if (lane < step) terms[lane] += terms[lane + step];
    kernel::workgroup::barrier();
  }
  return terms[0];
}

// The encoder and decoder share the same channel sum and reduction order.
// The ConvNeXt layer centers its channels before computing their variance.
template<class Output>
[[loom::inline, loom::fastmath]] void normalize(const float* input, const float* gain, const float* bias, Output* output, unsigned width, unsigned center, float* terms) {
  unsigned row = kernel::workgroup::id.y;
  unsigned lane = kernel::workitem::id.x;
  float mean = 0.0f;
  if (center) {
    float sum = 0.0f;
    for (unsigned k = lane; k < width; k += group_size) sum += input[row * width + k];
    mean = group_sum(sum, terms) / float(width);
    kernel::workgroup::barrier();
  }
  float squares = 0.0f;
  for (unsigned k = lane; k < width; k += group_size) {
    float delta = input[row * width + k] - mean;
    squares += delta * delta;
  }
  float inv = math::rsqrtf(group_sum(squares, terms) / float(width) + (center ? 1.e-6f : 1.e-5f));
  for (unsigned k = lane; k < width; k += group_size) {
    float scaled = (input[row * width + k] - mean) * inv * gain[k];
    output[row * width + k] = static_cast<Output>(center ? scaled + bias[k] : scaled);
  }
}
}  // namespace

extern "C" [[loom::kernel(fish::rows_xy), loom::fastmath]] void dac_norm(const float* input, const float* gain, const float* bias, float* output, unsigned width, unsigned center) {
  LOOM_WORKGROUP float terms[group_size];
  normalize(input, gain, bias, output, width, center, terms);
}

extern "C" [[loom::kernel(fish::rows_xy), loom::fastmath]] void fish_encoder_rms_f16(const float* input, const float* gain, _Float16* output, unsigned width) {
  LOOM_WORKGROUP float terms[group_size];
  normalize(input, gain, nullptr, output, width, 0, terms);
}

extern "C" [[loom::kernel(fish::frames_xyz), loom::fastmath]] void dac_rope(const float* input, const unsigned* members, float* output, unsigned frames, unsigned rate) {
  unsigned pair = channel_id();
  if (pair >= channels / 2) return;
  unsigned time = kernel::workgroup::id.y;
  unsigned packed = kernel::workgroup::id.z;
  unsigned i = ((packed * frames + time) * (channels / 2) + pair) * 2;
  // Interleaved rotary pairs, theta = 10000 and head width = 64.
  float angle = float(members[2 * packed + 1] * rate + time) * math::expf(-0.2878231366242557f * float(pair % (head_size / 2)));
  float cosine = math::cosf(angle), sine = math::sinf(angle);
  float even = input[i], odd = input[i + 1];
  output[i] = even * cosine - odd * sine;
  output[i + 1] = even * sine + odd * cosine;
}

// Round each product before performing the head's descending pairwise sum.
[[loom::inline]] static float codec_key_partial(const float* q, const float* key) {
  float terms[8];
  [[loom::unroll]] for (unsigned i = 0; i < 8; ++i) terms[i] = q[i] * key[i * 8];
  return ((terms[0] + terms[4]) + (terms[2] + terms[6])) +
         ((terms[1] + terms[5]) + (terms[3] + terms[7]));
}

// One workgroup computes one query/head. The oldest 127 entries come from the
// resident ring. Queries in the current chunk can also see its earlier keys.
extern "C" [[loom::kernel(fish::frames_xyz), loom::fastmath]] void dac_attention(const float* query, const float* keys, const float* values, const unsigned* members, const float* past_keys, const float* past_values, float* output, unsigned frames, unsigned slot_stride, unsigned window_history, unsigned rate) {
  unsigned head = kernel::workgroup::id.x, time = kernel::workgroup::id.y;
  unsigned packed = kernel::workgroup::id.z, lane = kernel::workitem::id.x;
  unsigned position = members[2 * packed + 1] * rate, resident = members[2 * packed];
  unsigned end = position + time;
  unsigned first = end - (end < window_history ? end : window_history);
  unsigned row = (packed * frames + time) * channels + head * head_size;
  // Eight lanes reduce one key, with eight keys in flight. The products and
  // descending tree have the same rounding order for a full tile and its tail.
  constexpr unsigned keys_per_tile = 8;
  constexpr unsigned lanes_per_key = group_size / keys_per_tile;
  unsigned part = lane % lanes_per_key, key = lane / lanes_per_key;
  float query_part[head_size / lanes_per_key];
  [[loom::unroll]] for (unsigned i = 0; i < head_size / lanes_per_key; ++i)
    query_part[i] = query[row + part + i * lanes_per_key];
  LOOM_WORKGROUP float partial[group_size];
  float maximum = -3.4e38f, denominator = 0.0f, numerator = 0.0f;
  for (unsigned base = first; base <= end; base += keys_per_tile) {
    unsigned count = end - base + 1 < keys_per_tile ? end - base + 1 : keys_per_tile;
    if (key < count) {
      unsigned j = base + key;
      bool past = j < position;
      unsigned src = past ? j % window_history : packed * frames + j - position;
      const float* keys_row = (past ? past_keys + resident * slot_stride : keys) + src * channels + head * head_size;
      partial[lane] = codec_key_partial(query_part, keys_row + part);
    }
    kernel::workgroup::barrier();
    [[loom::unroll]] for (unsigned level = 0; level < 3; ++level) {
      unsigned step = lanes_per_key >> (level + 1);
      if (key < count && part < step) partial[lane] += partial[lane + step];
      kernel::workgroup::barrier();
    }
    for (unsigned t = 0; t < count; ++t) {
      unsigned j = base + t;
      bool past = j < position;
      unsigned src = past ? j % window_history : packed * frames + j - position;
      unsigned i = src * channels + head * head_size + lane;
      float score = partial[t * lanes_per_key] * 0.125f;
      float next = math::maxnumf(maximum, score);
      float previous = math::expf(maximum - next), current = math::expf(score - next);
      numerator = numerator * previous + (past ? past_values[resident * slot_stride + i] : values[i]) * current;
      denominator = denominator * previous + current;
      maximum = next;
    }
    kernel::workgroup::barrier();
  }
  output[row + lane] = numerator / denominator;
}

// Semantic and residual embeddings have width eight. Each book projects to
// 1024 channels separately, with its own bias, before the ten results are summed.
extern "C" [[loom::kernel(fish::frames_xyz), loom::fastmath]] void dac_books(const unsigned* spans, const unsigned short* stream, unsigned origin, unsigned stride, const float* embeddings, const float* weights, const float* bias, float* output, unsigned frames) {
  unsigned c = channel_id();
  unsigned ordinal = kernel::workgroup::id.z, local = kernel::workgroup::id.y;
  const unsigned* span = spans + ordinal * 4;
  // A short final block repeats its last real input. Causal waveform history
  // only publishes its live prefix; stale ring entries must never be decoded.
  unsigned frame = span[1] + (local < span[3] ? local : span[3] ? span[3] - 1 : 0);
  const unsigned short* codes = stream + origin + fish::batch::code_index(span[0], frame, stride);
  unsigned row = ordinal * frames + local;
  float result = 0.0f;
  for (unsigned book = 0; book < 10; ++book) {
    unsigned start = book ? 4096 + (book - 1) * 1024 : 0;
    // The tower emits 12-bit codes. Its residual vocabulary is larger than the
    // DAC's. Only the waveform lookup saturates; prompt replay keeps the code.
    unsigned last = book ? 1023 : 4095;
    unsigned code = span[3] ? codes[book] : 0;
    unsigned entry = start + (code < last ? code : last);
    float sum = 0.0f;
    for (unsigned d = 0; d < 8; ++d) {
      sum += embeddings[entry * 8 + d] * weights[(book * 8 + d) * channels + c];
    }
    result += sum + bias[book * channels + c];
  }
  output[row * channels + c] = result;
}
#undef FISH_KERNEL
