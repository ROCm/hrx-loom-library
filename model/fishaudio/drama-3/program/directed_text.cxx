// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/index.h>

// The same grammar admits new lines and lines imported from a saved take.
// Speaker tags describe positions in the ordered speaker references. Stage directions stay
// ordinary text, including their exact whitespace and punctuation.
namespace {
using Size = decltype(sizeof(0));

template <Size N>
bool starts_with(const unsigned char* bytes, Size remaining, const char (&literal)[N]) {
  if (remaining < N - 1) return false;
  for (Size i = 0; i < N - 1; ++i) {
    if (bytes[i] != static_cast<unsigned char>(literal[i])) return false;
  }
  return true;
}

bool whitespace(unsigned cp) {
  return (cp >= 9 && cp <= 13) || cp == 32 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
         cp == 0x202f || cp == 0x205f || cp == 0x3000;
}
}  // namespace

// Bit i records an explicit speaker i. A negative result rejects the line.
int fish_directed_text_speakers(const unsigned char* text, loom::type::offset byte_length) {
  Size length = static_cast<unsigned long long>(byte_length);
  bool content = false;
  int speakers = 0;
  for (Size i = 0; i < length;) {
    const unsigned char* bytes = text + i;
    Size remaining = length - i;
    unsigned first = bytes[0];
    if (first == '<' && remaining >= 2 && bytes[1] == '|') {
      if (starts_with(bytes, remaining, "<|im_start|>") || starts_with(bytes, remaining, "<|im_end|>") ||
          starts_with(bytes, remaining, "<|voice|>") || starts_with(bytes, remaining, "<|text|>") ||
          starts_with(bytes, remaining, "<|interleave|>") || starts_with(bytes, remaining, "<|semantic:")) return -1;
      if (starts_with(bytes, remaining, "<|speaker")) {
        if (!starts_with(bytes, remaining, "<|speaker:") || remaining < 13) return -1;
        unsigned digit = bytes[10];
        if (digit < '0' || digit > '9') return -1;
        unsigned ordinal = digit - '0';
        Size end = 11;
        if (bytes[end] >= '0' && bytes[end] <= '9') {
          if (digit != '1' || bytes[end] > '5') return -1;
          ordinal = 10 + bytes[end] - '0';
          ++end;
        }
        if (remaining < end + 2 || bytes[end] != '|' || bytes[end + 1] != '>') return -1;
        speakers |= 1 << ordinal;
        i += end + 2;
        content = true;
        continue;
      }
    }
    // Decode one Unicode scalar. Non-shortest forms, surrogates, and values
    // outside Unicode are invalid before any tokenizer sees this buffer.
    unsigned cp = first;
    Size width = 1;
    if (first >= 0x80) {
      if (first < 0xc2 || first > 0xf4) return -1;
      width = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
      if (remaining < width) return -1;
      cp = first & (0x7fu >> width);
      for (Size part = 1; part < width; ++part) {
        unsigned byte = bytes[part];
        if ((byte & 0xc0) != 0x80) return -1;
        cp = (cp << 6) | (byte & 0x3f);
      }
      if ((width == 3 && cp < 0x800) || (width == 4 && cp < 0x10000) ||
          (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) return -1;
    }
    content |= !whitespace(cp);
    i += width;
  }
  return content ? speakers : -1;
}

bool fish_directed_text_valid(const unsigned char* text, loom::type::offset byte_length) {
  return fish_directed_text_speakers(text, byte_length) >= 0;
}
