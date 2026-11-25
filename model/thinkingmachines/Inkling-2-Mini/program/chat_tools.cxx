// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <loomcxx/buffer.h>
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>

namespace inkling {

using Byte = unsigned char;
using Bytes = loom::type::buffer<const Byte>;
using Storage = loom::type::buffer<Byte>;
using Size = long long;
using Offset = loom::type::offset;

// Tags of the native json.members_range record.
constexpr Size kString = 0;
constexpr Size kNumber = 1;
constexpr Size kObject = 2;
constexpr Size kArray = 3;
constexpr Size kNull = 6;

struct Members {
  // Immediate key/value ranges relative to the original JSON buffer.
  Bytes records;
  // Container kind reported by json.members_range.
  int kind;
  // Number of five-word records.
  Size count;
};

[[loom::import("json", "members_range")]] Members members(Bytes source,
                                                          Size begin,
                                                          Size length);
[[loom::import("json", "unescape")]] Size unescape(Bytes source, Size begin,
                                                   Size length, Storage target,
                                                   Size offset);
[[loom::import("json", "parse_f64")]] double parse_number(Bytes source,
                                                          Size begin,
                                                          Size length);
[[loom::symbol("text.format_fraction")]] Bytes format_fraction(double value);

struct Bounds {
  // First non-whitespace byte.
  Offset begin;
  // End of the trimmed UTF-8 range.
  Offset end;
};
[[loom::symbol("text.trim")]] Bounds trim(Bytes source);
[[loom::import("input", "require")]] void require(int condition,
                                                  Bytes diagnostic);

namespace {
[[loom::inline]] static Size length(Bytes value) {
  return static_cast<unsigned long long>(loom::buffer::length(value));
}
[[loom::inline]] static Offset at(Size value) {
  loom::assume(value >= 0);
  return Offset{static_cast<unsigned long long>(value)};
}
[[loom::inline]] static Storage storage(Size size) {
  return loom::buffer::root(
      loom::buffer::alloca<loom::memory_space::private_>(at(size)));
}
[[loom::inline]] static Bytes read_only(Storage value) {
  return loom::buffer::cast<const Byte>(value);
}

#define LITERAL(text) loom::buffer::root(loom::buffer::constant(text))

struct Slice {
  // Byte position in the source buffer.
  Size begin;
  // Number of bytes in this value.
  Size length;
};

struct Field {
  // Object member key, excluding quotes.
  Slice key;
  // Raw value, excluding quotes for strings.
  Slice value;
  // JSON member type as reported by the runtime.
  Size type;
};

[[loom::inline]] static Field field(Members entries, Size index) {
  auto words = loom::buffer::view<5>(
      loom::buffer::cast<const Size>(entries.records), at(index * 40), {});
  return {{words[0], words[1]}, {words[2], words[3]}, words[4]};
}

[[loom::inline]] static Byte byte(Bytes value, Size index) {
  return loom::buffer::view<1>(value, at(index), {})[0];
}

int compare(Bytes left, Slice a, Bytes right, Slice b) {
  Size common = a.length < b.length ? a.length : b.length;
  int prefix = loom::buffer::compare::bytes(left, at(a.begin), right,
                                            at(b.begin), at(common));
  if (prefix) {
    return prefix;
  }
  return a.length < b.length ? -1 : (a.length > b.length ? 1 : 0);
}

[[loom::inline]] static bool equals_range(Bytes source, Slice range, Bytes name) {
  return compare(source, range, name, {0, length(name)}) == 0;
}
[[loom::inline]] static bool equal(Bytes left, Bytes right) {
  return equals_range(left, {0, length(left)}, right);
}

struct Writer {
  // Growable UTF-8 storage for this rendering transaction.
  Storage output;
  // Number of bytes already written.
  Size used;
  // Number of bytes allocated.
  Size capacity;

  [[loom::inline]] void reserve(Size extra) {
    Size total = used + extra;
    if (total <= capacity) {
      return;
    }
    Size next = capacity * 2;
    if (next < total) {
      next = total;
    }
    Storage allocation = storage(next);
    loom::buffer::copy(output, at(0), allocation, at(0), at(used));
    output = allocation;
    capacity = next;
  }
  [[loom::inline]] void append(Bytes source, Slice range) {
    reserve(range.length);
    loom::buffer::copy(source, at(range.begin), output, at(used),
                       at(range.length));
    used += range.length;
  }
  [[loom::inline]] void append(Bytes source) {
    append(source, {0, length(source)});
  }
  [[loom::inline]] void put(Byte value) {
    reserve(1);
    loom::buffer::view<1>(output, at(used), {})[0] = value;
    ++used;
  }
  [[loom::inline]] Bytes finish() const {
    Storage result = storage(used);
    loom::buffer::copy(output, at(0), result, at(0), at(used));
    return read_only(result);
  }
};

[[loom::inline]] static Writer writer(Size capacity) {
  return {storage(capacity), 0, capacity};
}

Bytes decoded(Bytes source, Slice raw) {
  Writer result = writer(raw.length);
  result.used = unescape(source, raw.begin, raw.length, result.output, 0);
  return result.finish();
}

void quote(Writer& out, Bytes text, Slice range) {
  const Bytes hex = LITERAL("0123456789abcdef");
  out.put('"');
  Size start = range.begin;
  Size end = start + range.length;
  for (Size i = start; i < end; ++i) {
    Byte c = byte(text, i);
    if (c >= 32 && c != '"' && c != '\\') {
      continue;
    }
    out.append(text, {start, i - start});
    out.put('\\');
    if (c == '"' || c == '\\') {
      out.put(c);
    } else if (c == 8) {
      out.put('b');
    } else if (c == 9) {
      out.put('t');
    } else if (c == 10) {
      out.put('n');
    } else if (c == 12) {
      out.put('f');
    } else if (c == 13) {
      out.put('r');
    } else {
      out.append(LITERAL("u00"));
      out.put(byte(hex, c >> 4));
      out.put(byte(hex, c & 15));
    }
    start = i + 1;
  }
  out.append(text, {start, end - start});
  out.put('"');
}

[[loom::inline]] static Field lookup(Bytes source, Members entries,
                                     Bytes wanted) {
  Field result = {{0, 0}, {0, 0}, -1};
  for (Size i = 0; i < entries.count; ++i) {
    Field member = field(entries, i);
    if (member.key.length == length(wanted)) {
      if (compare(source, member.key, wanted, {0, length(wanted)}) == 0) {
        result = member;
      }
    } else if (member.key.length > length(wanted) &&
               equal(decoded(source, member.key), wanted)) {
      result = member;
    }
  }
  return result;
}

// The work stack stores source ranges and punctuation. Container expansion
// retains integer records only, so nested schemas need no recursive VM calls.
void push(Writer& stack, Slice range, Size type) {
  stack.reserve(24);
  auto words = loom::buffer::view<3>(loom::buffer::cast<Size>(stack.output),
                                     at(stack.used), {});
  words[0] = range.begin;
  words[1] = range.length;
  words[2] = type;
  stack.used += 24;
}

void canonical(Writer& out, Bytes source, Slice initial, Size initial_type,
               bool sort_nested = true) {
  Writer stack = writer(192);
  push(stack, initial, initial_type);
  while (stack.used) {
    stack.used -= 24;
    auto words = loom::buffer::view<3>(
        loom::buffer::cast<const Size>(stack.output), at(stack.used), {});
    Slice value{words[0], words[1]};
    Size type = words[2];
    if (type < 0) {
      out.put(static_cast<Byte>(-type));
      continue;
    }
    if (type == kString) {
      Bytes text = decoded(source, value);
      quote(out, text, {0, length(text)});
      continue;
    }
    if (type != kObject && type != kArray) {
      out.append(source, value);
      continue;
    }
    Members entries = members(source, value.begin, value.length);
    bool object = type == kObject;
    out.put(object ? '{' : '[');
    push(stack, {}, object ? -'}' : -']');
    auto* order = loom::buffer::alloca<Size, loom::memory_space::private_>(
        loom::type::index{entries.count * 3});
    auto* offsets = order + entries.count;
    auto* sizes = offsets + entries.count;
    bool sorted = object && (sort_nested || value.begin == initial.begin);
    Storage keys = storage(sorted ? value.length : 0);
    Size key_end = 0;
    for (Size i = 0; i < entries.count; ++i) {
      Size insert = i;
      if (sorted) {
        Field f = field(entries, i);
        offsets[i] = key_end;
        sizes[i] = unescape(source, f.key.begin, f.key.length, keys, key_end);
        key_end += sizes[i];
        while (insert > 0) {
          Size prior = order[insert - 1];
          if (compare(read_only(keys), {offsets[prior], sizes[prior]},
                      read_only(keys), {offsets[i], sizes[i]}) <= 0) {
            break;
          }
          order[insert] = prior;
          --insert;
        }
      }
      order[insert] = i;
    }
    for (Size i = entries.count; i > 0; --i) {
      Field child = field(entries, order[i - 1]);
      push(stack, child.value, child.type);
      if (object) {
        push(stack, {}, -':');
        push(stack, child.key, 0);
      }
      if (i > 1) {
        push(stack, {}, -',');
      }
    }
  }
}
}  // namespace

static Bytes declare_tools(Bytes schemas) {
  Members tools = members(schemas, 0, length(schemas));
  if (!tools.count) {
    return LITERAL("");
  }
  Writer out = writer(length(schemas) + 96);
  out.append(LITERAL("<|message_system|>tool_declare<|content_xml|>["));
  for (Size i = 0; i < tools.count; ++i) {
    Field element = field(tools, i);
    require(element.type == kObject,
            LITERAL("tool declaration must be an object"));
    Members tool = members(schemas, element.value.begin, element.value.length);
    Field wrapper = lookup(schemas, tool, LITERAL("function"));
    Members function_fields = tool;
    if (wrapper.type == kObject) {
      function_fields =
          members(schemas, wrapper.value.begin, wrapper.value.length);
    }
    Field name = lookup(schemas, function_fields, LITERAL("name"));
    Field description =
        lookup(schemas, function_fields, LITERAL("description"));
    Field parameters = lookup(schemas, function_fields, LITERAL("parameters"));
    Field type = lookup(schemas, tool, LITERAL("type"));
    require(name.type == kString && name.value.length,
            LITERAL("tool declaration needs a function name"));
    if (i) {
      out.put(',');
    }
    out.append(LITERAL("{\"description\":"));
    if (description.type == kString) {
      canonical(out, schemas, description.value, kString);
    } else {
      out.append(LITERAL("\"\""));
    }
    out.append(LITERAL(",\"name\":"));
    canonical(out, schemas, name.value, kString);
    out.append(LITERAL(",\"parameters\":"));
    if (parameters.type == kObject) {
      canonical(out, schemas, parameters.value, kObject);
    } else {
      out.append(LITERAL("{}"));
    }
    out.append(LITERAL(",\"type\":"));
    if (type.type == kString && type.value.length) {
      canonical(out, schemas, type.value, kString);
    } else {
      out.append(LITERAL("\"function\""));
    }
    out.put('}');
  }
  out.append(LITERAL("]<|end_message|>"));
  return out.finish();
}

namespace {

bool matches(Bytes source, Size start, Bytes marker) {
  Size size = length(marker);
  return start >= 0 && start + size <= length(source) &&
         loom::buffer::compare::bytes(source, at(start), marker, at(0),
                                      at(size)) == 0;
}

Size find(Bytes source, Size start, Bytes marker) {
  Size last = length(source) - length(marker);
  Size i = start;
  while (i <= last &&
         !(byte(source, i) == byte(marker, 0) && matches(source, i, marker))) {
    ++i;
  }
  return i <= last ? i : length(source);
}

bool space(Byte c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

Size skip_space(Bytes source, Size position) {
  while (position < length(source) && space(byte(source, position))) {
    ++position;
  }
  return position;
}

// Frame one JSON object before handing it to the validating JSON module.
// A closing brace or Inkling marker inside a string is ordinary tool data.
Size object_end(Bytes source, Size begin) {
  Size depth = 0;
  bool string = false, escaped = false;
  Size i = begin;
  do {
    Byte c = byte(source, i);
    if (string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        string = false;
      }
    } else if (c == '"') {
      string = true;
    } else if (c == '{' || c == '[') {
      ++depth;
    } else if (c == '}' || c == ']') {
      --depth;
    }
    ++i;
  } while (i < length(source) && depth > 0);
  return depth == 0 ? i : -1;
}

}  // namespace

[[loom::symbol("inkling.tools.call")]] Bytes render_call(Bytes name,
                                                         Bytes arguments) {
  Size begin = skip_space(arguments, 0);
  require(begin < length(arguments) && byte(arguments, begin) == '{',
          LITERAL("Inkling function arguments must be a JSON object"));
  Writer out = writer(length(name) * 2 + length(arguments) + 96);
  out.append(LITERAL("<|message_model|>"));
  out.append(name);
  out.append(LITERAL("<|content_invoke_tool_json|>{\"name\":"));
  quote(out, name, {0, length(name)});
  out.append(LITERAL(",\"args\":"));
  canonical(out, arguments, {0, length(arguments)}, kObject, false);
  out.append(LITERAL("}<|end_message|>"));
  return out.finish();
}

namespace {

Bytes string_value(Bytes source, Field member) {
  return member.type == kString ? decoded(source, member.value) : LITERAL("");
}

}  // namespace

// Normalize the public request vocabulary to the trained prompt numbers.
[[loom::symbol("inkling.chat.named_effort")]] Bytes named_effort(Bytes name) {
  Bounds bounds = trim(name);
  Size begin = static_cast<unsigned long long>(bounds.begin);
  Size end = static_cast<unsigned long long>(bounds.end);
  Slice key{begin, end - begin};
  if (equals_range(name, key, LITERAL("none"))) return LITERAL("0");
  if (equals_range(name, key, LITERAL("minimal"))) return LITERAL("0.1");
  if (equals_range(name, key, LITERAL("low"))) return LITERAL("0.2");
  if (equals_range(name, key, LITERAL("medium"))) return LITERAL("0.7");
  if (equals_range(name, key, LITERAL("high"))) return LITERAL("0.9");
  if (equals_range(name, key, LITERAL("xhigh")) || equals_range(name, key, LITERAL("max"))) return LITERAL("0.99");
  return LITERAL("");
}

namespace {

Bytes effort_value(Bytes source, Field field) {
  if (field.type < 0 || field.type == kNull) return LITERAL("");
  if (field.type == kNumber) {
    double value = parse_number(source, field.value.begin, field.value.length);
    require(value >= 0 && value <= 0.99, LITERAL("reasoning_effort must be in [0, 0.99]"));
    return format_fraction(value);
  }
  require(field.type == kString,
          LITERAL("reasoning_effort must be a name or a number in [0, 0.99]"));
  Bytes number = named_effort(decoded(source, field.value));
  require(length(number) != 0, LITERAL("Unknown Inkling reasoning_effort"));
  return number;
}

Bytes reasoning_effort(Bytes request, Members root) {
  const Bytes key = LITERAL("reasoning_effort");
  Bytes effort = effort_value(request, lookup(request, root, key));
  Field kwargs = lookup(request, root, LITERAL("chat_template_kwargs"));
  if (kwargs.type >= 0 && kwargs.type != kNull) {
    require(kwargs.type == kObject, LITERAL("chat_template_kwargs must be an object"));
    Members options = members(request, kwargs.value.begin, kwargs.value.length);
    Bytes nested = effort_value(request, lookup(request, options, key));
    if (length(nested)) {
      require(!length(effort) || equal(effort, nested),
              LITERAL("Conflicting reasoning_effort values"));
      return nested;
    }
  }
  return length(effort) ? effort : LITERAL("0.9");
}

[[loom::inline]] Bytes effort_prefix() {
  return LITERAL("<|message_system|><|content_text|>Thinking effort level: ");
}

void write_effort(Writer& out, Bytes value) {
  out.append(effort_prefix());
  out.append(value);
  out.append(LITERAL("<|end_message|>"));
}

void envelope(Writer& out, Bytes role, Bytes name, Bytes channel,
              Bytes content) {
  out.append(role);
  out.append(name);
  out.append(channel);
  out.append(content);
  out.append(LITERAL("<|end_message|>"));
}

// Only call IDs and names outlive their message. Offsets borrow the complete
// request, whose lifetime covers this one formatting transaction.
void remember(Writer& names, Field id, Field name) {
  if (id.type != kString || !id.value.length) {
    return;
  }
  names.reserve(32);
  auto record = loom::buffer::view<4>(loom::buffer::cast<Size>(names.output),
                                      at(names.used), {});
  record[0] = id.value.begin;
  record[1] = id.value.length;
  record[2] = name.value.begin;
  record[3] = name.value.length;
  names.used += 32;
}

Bytes resolve_name(Bytes source, const Writer& names, Bytes id) {
  Bytes name = LITERAL("");
  Size cursor = names.used;
  while (cursor && !length(name)) {
    cursor -= 32;
    auto record = loom::buffer::view<4>(
        loom::buffer::cast<const Size>(names.output), at(cursor), {});
    if (equal(decoded(source, {record[0], record[1]}), id)) {
      name = decoded(source, {record[2], record[3]});
    }
  }
  return name;
}

void text_parts(Writer& out, Bytes source, Field content, Bytes header,
                Bytes name, bool empty_text) {
  Bytes text = LITERAL("<|content_text|>");
  if (content.type == kString) {
    if (content.value.length || empty_text) {
      envelope(out, header, name, text, decoded(source, content.value));
    }
  } else if (content.type == kArray) {
    Members parts = members(source, content.value.begin, content.value.length);
    for (Size i = 0; i < parts.count; ++i) {
      Field part = field(parts, i);
      if (part.type == kString) {
        envelope(out, header, name, text, decoded(source, part.value));
      } else {
        require(part.type == kObject,
                LITERAL("Inkling content parts must be text"));
        Members fields = members(source, part.value.begin, part.value.length);
        Bytes kind =
            string_value(source, lookup(source, fields, LITERAL("type")));
        require(!length(kind) || equal(kind, LITERAL("text")) ||
                    equal(kind, LITERAL("input_text")),
                LITERAL("This Inkling decoder accepts text input"));
        envelope(out, header, name, text,
                 string_value(source, lookup(source, fields, LITERAL("text"))));
      }
    }
  }
}

void history_calls(Writer& out, Writer& names, Bytes source, Field calls,
                   Bytes assistant_name) {
  if (calls.type != kArray) {
    return;
  }
  Members list = members(source, calls.value.begin, calls.value.length);
  for (Size i = 0; i < list.count; ++i) {
    Field item = field(list, i);
    Members record = members(source, item.value.begin, item.value.length);
    Field function_fields = lookup(source, record, LITERAL("function"));
    require(function_fields.type == kObject,
            LITERAL("Inkling assistant call requires a function"));
    Members function = members(source, function_fields.value.begin,
                               function_fields.value.length);
    Field key = lookup(source, function, LITERAL("name"));
    Bytes name = string_value(source, key);
    require(length(name) &&
                (!length(assistant_name) || equal(name, assistant_name)),
            LITERAL("Invalid Inkling assistant function name"));
    Field arguments = lookup(source, function, LITERAL("arguments"));
    require(arguments.type == kString,
            LITERAL("OpenAI function arguments must be a "
                    "JSON object encoded as a string"));
    remember(names, lookup(source, record, LITERAL("id")), key);
    out.append(render_call(name, decoded(source, arguments.value)));
  }
}

}  // namespace

// Only an empty string has a text envelope. An absent field, null, and []
// have the same empty decoded span and part directory at the service boundary.
[[loom::symbol("inkling.chat.string_content")]] bool string_content(Bytes message) {
  Members fields = members(message, 0, length(message));
  return lookup(message, fields, LITERAL("content")).type == kString;
}

// Incremental renderers emit the effort as a single system message. The
// whole-history renderer can append those same bytes to its existing writer.
[[loom::symbol("inkling.chat.effort_message")]] Bytes effort_message(Bytes request) {
  Bytes value = reasoning_effort(request, members(request, 0, length(request)));
  Writer out = writer(length(effort_prefix()) + length(value) + length(LITERAL("<|end_message|>")));
  write_effort(out, value);
  return read_only(out.output);
}

[[loom::symbol("inkling.chat.prompt")]] Bytes prompt(Bytes request,
                                                     Bytes schemas) {
  const Bytes system = LITERAL("system"), user = LITERAL("user"),
              assistant = LITERAL("assistant"), tool = LITERAL("tool");
  Writer out = writer(length(request));
  out.append(declare_tools(schemas));
  Writer names = writer(0);
  Members root = members(request, 0, length(request));
  Bytes effort = reasoning_effort(request, root);
  Field history = lookup(request, root, LITERAL("messages"));
  Members messages =
      members(request, history.value.begin, history.value.length);
  bool effort_written = false;
  for (Size i = 0; i < messages.count; ++i) {
    Field entry = field(messages, i);
    Members message_fields =
        members(request, entry.value.begin, entry.value.length);
    Bytes role =
        string_value(request, lookup(request, message_fields, LITERAL("role")));
    bool is_system = equal(role, system) || equal(role, LITERAL("developer"));
    bool is_user = equal(role, user);
    bool is_assistant = equal(role, assistant);
    bool is_tool = equal(role, tool);
    require(is_system || is_user || is_assistant || is_tool,
            LITERAL("Unknown Inkling message role"));
    if (!effort_written && !is_system) {
      write_effort(out, effort);
      effort_written = true;
    }
    Bytes header = is_system      ? LITERAL("<|message_system|>")
                   : is_user      ? LITERAL("<|message_user|>")
                   : is_assistant ? LITERAL("<|message_model|>")
                                  : LITERAL("<|message_tool|>");
    Bytes name = LITERAL("");
    if (is_tool || is_assistant) {
      name = string_value(request,
                          lookup(request, message_fields, LITERAL("name")));
    }
    if (is_tool && !length(name)) {
      Bytes id = string_value(
          request, lookup(request, message_fields, LITERAL("tool_call_id")));
      if (length(id)) {
        name = resolve_name(request, names, id);
        require(length(name) != 0, LITERAL("Unknown Inkling tool_call_id"));
      }
    }
    Field content = lookup(request, message_fields, LITERAL("content"));
    if (is_assistant) {
      Bytes thought = string_value(
          request,
          lookup(request, message_fields, LITERAL("reasoning_content")));
      Field calls = lookup(request, message_fields, LITERAL("tool_calls"));
      if (length(thought)) {
        envelope(out, header, name, LITERAL("<|content_thinking|>"), thought);
      }
      bool has_calls =
          calls.type == kArray &&
          members(request, calls.value.begin, calls.value.length).count != 0;
      text_parts(out, request, content, header, name,
                 !length(thought) && !has_calls);
      history_calls(out, names, request, calls, name);
      out.append(LITERAL("<|content_model_end_sampling|>"));
    } else {
      text_parts(out, request, content, header, name, true);
    }
  }
  if (!effort_written) {
    write_effort(out, effort);
  }
  return out.finish();
}

[[loom::symbol("inkling.tools.parse")]] Bytes parse_calls(Bytes source,
                                                          Size truncated) {
  const Bytes model = LITERAL("<|message_model|>");
  const Bytes invoke = LITERAL("<|content_invoke_tool_json|>");
  const Bytes end = LITERAL("<|end_message|>");
  const Bytes none = LITERAL("[]");
  Size size = length(source);
  // Ordinary text turns have no invocation envelope to decode.
  if (find(source, 0, invoke) == size) {
    return none;
  }
  Writer out = writer(64);
  out.put('[');
  Size count = 0;
  Size position = 0;
  while (position < size) {
    Size start = find(source, position, model);
    if (start == size) {
      break;
    }
    Size name_start = start + length(model);
    Size marker = find(source, name_start, LITERAL("<|"));
    if (!matches(source, marker, invoke)) {
      Size stop = find(source, marker, end);
      if (stop == size) {
        break;
      }
      position = stop + length(end);
      continue;
    }
    Size body = skip_space(source, marker + length(invoke));
    if (body == size && truncated) {
      break;
    }
    require(body < size && byte(source, body) == '{',
            LITERAL("Inkling tool invocation needs a JSON object"));
    Size extent = object_end(source, body);
    if (extent < 0 && truncated) {
      break;
    }
    require(extent >= 0, LITERAL("unterminated Inkling tool invocation"));
    Size stop = skip_space(source, extent);
    if (!matches(source, stop, end) && truncated) {
      break;
    }
    require(matches(source, stop, end),
            LITERAL("Inkling tool invocation needs its message terminator"));
    Members call = members(source, body, extent - body);
    Field key = lookup(source, call, LITERAL("name"));
    Field args = lookup(source, call, LITERAL("args"));
    require(key.type == kString && args.type == kObject,
            LITERAL("Inkling tool invocation requires a name and args object"));
    Bytes name = decoded(source, key.value);
    require(compare(source, {name_start, marker - name_start}, name,
                    {0, length(name)}) == 0,
            LITERAL("Inkling tool header and invocation names differ"));
    if (count++) {
      out.put(',');
    }
    out.append(LITERAL("{\"type\":\"function\",\"function\":{\"name\":"));
    quote(out, name, {0, length(name)});
    out.append(LITERAL(",\"arguments\":"));
    quote(out, source, args.value);
    out.append(LITERAL("}}"));
    position = stop + length(end);
  }
  out.put(']');
  return out.finish();
}

}  // namespace inkling
