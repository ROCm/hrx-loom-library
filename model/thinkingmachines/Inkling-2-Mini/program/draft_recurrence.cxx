// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/target.h>
#include <stdfloat>

namespace kernel = loom::kernel;
namespace approximate = loom::scalar::approximate;
using BFloat = std::bfloat16_t;
using Index = loom::type::index;
using Size = __SIZE_TYPE__;

constexpr unsigned hidden = 2304;
constexpr unsigned rank = 256;
constexpr unsigned proposals = 7;
constexpr unsigned outputs = 3 * rank;
constexpr unsigned weight_columns = 2 * rank + 2 * hidden;
constexpr unsigned subgroups = 4;

template <unsigned Columns>
static kernel::configuration column_grid(Index sessions, unsigned units) {
  unsigned count = static_cast<long long>(sessions);
  unsigned groups = count * (Columns / subgroups);
  unsigned budget = units * 8;
  return {{groups < budget ? groups : budget, 1, 1}, {subgroups * loom::target::subgroup::size(), 1, 1}};
}

// The joint projection has four input planes: prior state, token embedding,
// proposal features, and committed target features. The last two are known
// before any token is selected. Share the committed contraction over all live
// steps, and keep these contributions in FP32 through the recurrent update.
[[loom::kernel(column_grid<outputs>)]] void inkling_draft_joint(const unsigned* requests, const unsigned* depths, const BFloat* features, const BFloat* committed, const BFloat* weight, const float* bias, float* context) {
  unsigned lane = kernel::subgroup::lane_id(), width = kernel::subgroup::size();
  unsigned first = subgroups * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = subgroups * unsigned(kernel::workgroup::count.x);
  unsigned sessions = requests[0];
  for (unsigned work = first; work < sessions * outputs; work += stride) {
    unsigned session = work / outputs, column = work % outputs;
    unsigned depth = depths[session];
    if (!depth) continue;
    unsigned packed = depths[sessions + session];
    const BFloat* row = weight + Size(column) * weight_columns + 2 * rank;
    float shared = 0.f, per_step[proposals]{};
    for (unsigned k = lane; k < hidden; k += width) {
      shared += float(committed[Size(session) * hidden + k]) * float(row[hidden + k]);
      float w = float(row[k]);
      [[loom::unroll]] for (unsigned i = 0; i < proposals; ++i) {
        if (i < depth) per_step[i] += float(features[(Size(packed) + i) * hidden + k]) * w;
      }
    }
    shared = kernel::subgroup::reduce::addf(shared) + bias[column];
    [[loom::unroll]] for (unsigned i = 0; i < proposals; ++i) {
      if (i < depth) {
        float sum = kernel::subgroup::reduce::addf(per_step[i]);
        if (!lane) context[(Size(session) * proposals + i) * outputs + column] = shared + sum;
      }
    }
  }
}

// Step zero consumes one target anchor per session. Later steps read the
// previous token from the caller's selection rows. Their pitch is in token
// IDs so a caller can keep confidence statistics adjacent to each row.
[[loom::kernel(column_grid<rank>)]] void inkling_draft_recur(const unsigned* requests, const unsigned* depths, unsigned step, const unsigned* previous, unsigned previous_pitch, const BFloat* embeddings, const BFloat* weight, const float* context, BFloat* states, BFloat* latents) {
  unsigned lane = kernel::subgroup::lane_id(), width = kernel::subgroup::size();
  unsigned first = subgroups * unsigned(kernel::workgroup::id.x) + unsigned(kernel::subgroup::id());
  unsigned stride = subgroups * unsigned(kernel::workgroup::count.x);
  for (unsigned work = first; work < requests[0] * rank; work += stride) {
    unsigned session = work / rank, column = work % rank;
    if (step >= depths[session]) continue;
    Size row = Size(session) * proposals + step;
    unsigned token = previous[Size(session) * previous_pitch + (step ? step - 1 : 0)];
    const BFloat* coefficients = weight + Size(column) * weight_columns;
    float sum[3]{};
    for (unsigned k = lane; k < rank; k += width) {
      float embedding = float(embeddings[Size(token) * rank + k]);
      float state = step ? float(states[(row - 1) * rank + k]) : 0.f;
      [[loom::unroll]] for (unsigned role = 0; role < 3; ++role) {
        const BFloat* w = coefficients + Size(role) * rank * weight_columns;
        sum[role] += state * float(w[k]) + embedding * float(w[rank + k]);
      }
    }
    float gate_input = kernel::subgroup::reduce::addf(sum[0]);
    float update_input = kernel::subgroup::reduce::addf(sum[1]);
    float latent_input = kernel::subgroup::reduce::addf(sum[2]);
    if (!lane) {
      const float* fixed = context + row * outputs + column;
      float g = float(BFloat(fixed[0] + gate_input));
      float u = float(BFloat(fixed[rank] + update_input));
      float v = float(BFloat(fixed[2 * rank] + latent_input));
      // DSpark rounds these intermediate gate, state, and latent values to BF16.
      float gate = float(BFloat(1.f / (1.f + approximate::expf(-g))));
      float prior = step ? float(states[(row - 1) * rank + column]) : 0.f;
      float retained = float(BFloat(gate * prior));
      float update = float(BFloat(float(BFloat(1.f - gate)) * float(BFloat(approximate::tanhf(u)))));
      states[row * rank + column] = BFloat(retained + update);
      latents[row * rank + column] = BFloat(approximate::tanhf(v));
    }
  }
}
