// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace {

using Buffer = loom::type::buffer<const unsigned char>;
using Offset = loom::type::offset;

enum Channel : long long { Hidden = 0, Content = 1, Reasoning = 2 };

struct Delimiter {
  // Positive bytes consume framing, zero waits for more, and -1 is ordinary text.
  long long length;
  // Channel for the text following the consumed bytes.
  long long channel;
};

static Delimiter match(Delimiter found, Buffer response, Offset cursor, Offset available, bool streaming, const unsigned char* spelling, Channel channel) {
  if (found.length >= 0) return found;
  auto marker = loom::buffer::root(spelling);
  Offset length = loom::buffer::length(marker);
  bool partial = available < length;
  if (partial && !streaming) return found;
  if (loom::buffer::compare::bytes(response, cursor, marker, Offset{0}, partial ? available : length) != 0) return found;
  if (partial) return {0, found.channel};
  return {loom::offset::cast<long long>(length), channel};
}

}  // namespace

struct OutputSpan {
  // Destination of the bytes in [begin, end).
  long long kind;
  // First byte of this span in the decoded response.
  long long begin;
  // Cursor for the next call.
  long long end;
  // Channel in effect at that cursor.
  long long state;
};

// A streaming prefix such as "<|con" may still become framing. On completion
// the same bytes belong to the open channel. Complete markers are prefix-free.
OutputSpan text_output_next_v2(Buffer response, long long previous, long long state, int phase) {
  const Offset size = loom::buffer::length(response);
  const long long length = loom::offset::cast<long long>(size);
  // The service passes the cursor returned for the preceding response prefix.
  loom::assume(previous >= 0);
  if (previous >= length) return {Hidden, previous, previous, state};
  auto bytes = loom::buffer::view<loom::type::dynamic>(response, {loom::index::cast(size)});
  if (bytes[previous] == '<') {
    const Offset cursor = loom::offset::cast(previous);
    const Offset available = size - cursor;
    const bool streaming = phase == 0;
    Delimiter marker{-1, state};
    if (state == Hidden) {
      marker = match(marker, response, cursor, available, streaming, loom::buffer::constant("<|message_model|>"), Hidden);
      if (marker.length > 0) {
        const long long after = previous + marker.length;
        loom::assume(after >= 0);  // match consumed bytes inside the response.
        // A name following the header belongs to the tool decoder. Its input
        // starts at the header, even when the name arrives in a later chunk.
        if (after < length) {
          if (bytes[after] != '<') return {Hidden, previous, previous, state};
        } else if (streaming) {
          return {Hidden, previous, previous, state};
        }
      }
      marker = match(marker, response, cursor, available, streaming, loom::buffer::constant("<|content_thinking|>"), Reasoning);
      marker = match(marker, response, cursor, available, streaming, loom::buffer::constant("<|content_text|>"), Content);
    }
    marker = match(marker, response, cursor, available, streaming, loom::buffer::constant("<|end_message|>"), Hidden);
    marker = match(marker, response, cursor, available, streaming, loom::buffer::constant("<|content_model_end_sampling|>"), Hidden);
    if (marker.length >= 0) return {Hidden, previous, previous + marker.length, marker.channel};
  }
  long long end = previous + 1;
  for (; end < length; ++end) {
    loom::assume(end >= 0);
    if (bytes[end] == '<') break;
  }
  return {state, previous, end, state};
}
