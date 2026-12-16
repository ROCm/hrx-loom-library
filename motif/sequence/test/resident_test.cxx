// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/sequence/resident.h"
#include <loomcxx/check.h>

namespace resident = sequence::resident;
using resident::Word;

struct Storage {
  // The supplied directory starts inside the allocation.
  Word prefix[2];
  // An exclusive resident followed by a forked resident.
  Word directory[10];
  // The two residents use different physical pages.
  unsigned pages[3];
};

static constexpr Storage storage = {{0, 0},
    {64, 64, 0, 0, 80, 0x100000100ull, 0x200000200ull, 512, 19, 84},
    {31, 7, 13}};

static bool fork_endpoints(const Word* directory) {
  auto entry = resident::row(directory, 1);
  auto first = resident::binding(entry, 19);
  return first.at_fork && first.anchor == 0x100000100ull && first.writer == 0x200000200ull &&
      resident::read_origin(entry, 19) == first.anchor &&
      resident::read_origin(entry, 0x100000013ull) == first.writer &&
      resident::write_origin(entry) == first.writer;
}

static bool directory_endpoints() {
  auto exclusive = resident::row(storage.directory, 0);
  return resident::read_origin(exclusive, 0) == 64 && resident::read_origin(exclusive, 1) == 64 &&
      fork_endpoints(storage.directory);
}

static unsigned physical_page(bool forked) {
  return forked ? resident::page_map(storage.directory, 1)[1] : resident::page_map(storage.directory, 0)[0];
}

LOOM_CHECK_CASE(resident_directory) {
  const bool endpoints = directory_endpoints();
  const unsigned exclusive_page = physical_page(false);
  const unsigned forked_page = physical_page(true);
  loom::check::expect_equal(endpoints, true);
  loom::check::expect_equal(exclusive_page, 31u);
  loom::check::expect_equal(forked_page, 13u);
}
