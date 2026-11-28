// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <stdfloat>
#include "motif/tensor/argmax.h"
#include "epoch.h"
#include "vocabulary.h"

namespace kernel = loom::kernel;
using Index = loom::type::index;
using Size = __SIZE_TYPE__;
using BFloat = std::bfloat16_t;
using inkling::vocabulary;

constexpr unsigned channels = 2304;
// Each lane of the final reduction owns one vocabulary partition.
constexpr unsigned partitions = 128;

template <unsigned GroupsPerRow>
static kernel::configuration score_grid(Index live_rows, unsigned compute_units) {
  unsigned groups = loom::index::cast<unsigned>(live_rows) * GroupsPerRow;
  unsigned budget = compute_units * 8;
  return {{groups < budget ? groups : budget, 1, 1}, {partitions, 1, 1}};
}

// Only the live prefix of a window reaches the vocabulary projection. The
// head count and compact rows are published by the same dispatch.
[[loom::kernel(score_grid<1>)]]
void inkling_head_gather(const inkling::Epoch* epoch, unsigned first, unsigned capacity, unsigned* count, const inkling::ScoreRow* selected, const BFloat* hidden, BFloat* active) {
  unsigned remaining = epoch->scores - first;
  unsigned rows = remaining < capacity ? remaining : capacity;
  unsigned lane = kernel::workitem::id.x;
  if (kernel::workgroup::id.x == 0 && lane == 0) *count = rows;
  for (unsigned row = kernel::workgroup::id.x; row < rows; row += unsigned(kernel::workgroup::count.x)) {
    auto source = hidden + Size(selected[first + row].hidden) * channels;
    auto destination = active + Size(row) * channels;
    for (unsigned column = lane; column < channels; column += partitions) destination[column] = source[column];
  }
}

// Adjacent lanes read adjacent logits. Subsequent visits by the same lane
// have increasing token IDs, so a tie retains its earliest occurrence.
[[loom::kernel(score_grid<partitions>)]]
void inkling_head_part(const unsigned* count, const float* logits, unsigned* ids, float* scores) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned job = kernel::workgroup::id.x; job < *count * partitions; job += unsigned(kernel::workgroup::count.x)) {
    unsigned row = job / partitions;
    unsigned partition = job % partitions;
    auto input = logits + Size(row) * vocabulary;
    float best = -loom::infinity();
    unsigned winner = vocabulary;
    for (unsigned word = partition * partitions + lane; word < vocabulary; word += partitions * partitions) {
      float score = input[word];
      if (score > best) {
        best = score;
        winner = word;
      }
    }
    auto result = selection::workgroup_argmax(best, winner);
    if (lane == 0) {
      ids[job] = result.id;
      scores[job] = result.score;
    }
  }
}

[[loom::kernel(score_grid<1>)]]
void inkling_head_select(const unsigned* count, unsigned first, const inkling::ScoreRow* selected, const unsigned* ids, const float* scores, unsigned* output) {
  unsigned lane = kernel::workitem::id.x;
  for (unsigned row = kernel::workgroup::id.x; row < *count; row += unsigned(kernel::workgroup::count.x)) {
    unsigned slot = row * partitions + lane;
    auto result = selection::workgroup_argmax(scores[slot], ids[slot]);
    if (lane == 0) output[selected[first + row].destination] = result.id;
  }
}
