// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "motif/text/marker.h"
#include "model/meta-models/Muse-Glimmer-30B/program/atem.h"
#include "model/meta-models/Muse-Glimmer-30B/program/chat_tokens.h"
#include "program/text/output_controls.h"

namespace muse {
using namespace text::json;
#define STR(value) loom::buffer::root(loom::buffer::constant(value))
[[loom::import("input", "require")]] void require(int condition, Bytes message);
[[loom::symbol("text.bytes.range")]] Bytes bytes_range(Bytes source, Size position, Size count);
[[loom::import("json", "compact")]] Bytes compact(Bytes json);

namespace {
Bytes field_string(Bytes source, Field field) {
  return field.type == kString ? decoded(source, field.value) : STR("");
}

Members function(Bytes schemas, Field entry) {
  require(entry.type == kObject, STR("ATEM tool declaration requires an object"));
  Members descriptor = members(schemas, entry.value.begin, entry.value.length);
  Field wrapper = lookup(schemas, descriptor, LOOM_TEXT_JSON_KEY("function"));
  if (wrapper.type == kObject) return members(schemas, wrapper.value.begin, wrapper.value.length);
  return descriptor;
}

void json_value(Writer& out, Bytes source, Field field) {
  out = write_value(out, source, field.value, field.type, KeyOrder::source, Spacing::spaced);
}

Size find(Bytes source, Size position, Bytes match) {
  return static_cast<unsigned long long>(text::marker::find(source, at(position), match, false));
}
bool matches(Bytes source, Size position, Bytes match) {
  return text::marker::matches(source, at(position), match, false);
}
Size skip_space(Bytes source, Size position) {
  while (position < length(source)) {
    Byte value = byte(source, position);
    if (value != ' ' && value != '\t' && value != '\n' && value != '\r') break;
    ++position;
  }
  return position;
}

// A function name resolves its namespace at the first dot. The prompt keeps
// distinct namespaces in declaration order, including unqualified functions.
Bytes namespace_name(Bytes name) {
  const auto dot = text::bytes::find(name, at(0), '.');
  return bytes_range(name, 0, static_cast<unsigned long long>(dot));
}
bool contains_name(const Writer& names, Bytes candidate) {
  Size cursor = 0;
  while (cursor < names.used) {
    auto size = loom::buffer::view<1>(loom::buffer::cast<const Size>(names.output), at(cursor), {})[0];
    if (equals_range(read_only(names.output), {cursor + 8, size}, candidate)) return true;
    cursor += 8 + ((size + 7) & ~Size{7});
  }
  return false;
}
void add_name(Writer& names, Bytes name) {
  Size n = length(name);
  Size padded = (n + 7) & ~Size{7};
  names.reserve(8 + padded);
  loom::buffer::view<1>(loom::buffer::cast<Size>(names.output), at(names.used), {})[0] = n;
  names.used += 8;
  names.append(name);
  names.used += padded - n;
}

void quote_text(Writer& out, Bytes value) { quote(out, value, {0, length(value)}); }
}  // namespace

[[loom::symbol("muse.atem.definitions")]] ToolDefinitions tool_definitions(Bytes schemas, Bytes descriptions) {
  Members tools = members(schemas, 0, length(schemas));
  if (!tools.count) return {STR(""), STR("# Valid recipients: \"self\", \"user\".")};
  Writer body = writer(length(schemas) + 1536), recipients = writer(64), names = writer(96);
  recipients.append(STR("# Valid recipients: \"self\""));
  body.append(STR(
      "\n\n"
      "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n"
      "// Tool metadata\n"));
  Members namespace_descriptions = members(descriptions, 0, length(descriptions));
  for (Size i = 0; i < tools.count; ++i) {
    Members fn = function(schemas, tools[i]);
    Bytes name = field_string(schemas, lookup(schemas, fn, LOOM_TEXT_JSON_KEY("name")));
    require(length(name) != 0, STR("ATEM function needs a name"));
    Bytes ns = namespace_name(name);
    if (contains_name(names, ns)) continue;
    add_name(names, ns);
    recipients.append(STR(", \"")); recipients.append(ns); recipients.append(STR(".*\""));
    body.append(STR("{\"name\": ")); quote_text(body, ns); body.append(STR(", \"description\": "));
    Field description = lookup(descriptions, namespace_descriptions, ns);
    quote_text(body, field_string(descriptions, description)); body.append(STR("}\n"));
  }
  body.append(STR("// Function schemas"));
  for (Size i = 0; i < tools.count; ++i) {
    Members fn = function(schemas, tools[i]);
    body.append(STR("\n{\"name\": ")); json_value(body, schemas, lookup(schemas, fn, LOOM_TEXT_JSON_KEY("name")));
    body.append(STR(", \"description\": ")); quote_text(body, field_string(schemas, lookup(schemas, fn, LOOM_TEXT_JSON_KEY("description"))));
    body.append(STR(", \"parameters\": "));
    Field parameters = lookup(schemas, fn, LOOM_TEXT_JSON_KEY("parameters"));
    if (parameters.type == kObject) json_value(body, schemas, parameters);
    else body.append(STR("{}"));
    body.put('}');
  }
  body.append(STR(
      "\n\nHere's an example of how to call a function in the tool set:\n"
      "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
      "to=example_tool_name.example_function_name\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>"));
  recipients.append(STR(", \"user\"."));
  return {body.finish(), recipients.finish()};
}

[[loom::symbol("muse.atem.call")]] Bytes render_call(Bytes name, Bytes args, long long ordinal) {
  Members fields = members(args, 0, length(args));
  require(fields.kind == kObject, STR("ATEM function arguments must be a JSON object"));
  Writer out = writer(length(args) + length(name) * 2 + 96);
  if (ordinal) out.append(STR("<|eom|>"));
  out.append(STR("<|start|>assistant to=")); out.append(name);
  out.append(STR("<|message|><atem:function_calls>\n<atem:invoke name=\"")); out.append(name); out.append(STR("\">\n"));
  for (Size i = 0; i < fields.count; ++i) {
    Field arg = fields[i];
    out.append(STR("<atem:parameter name=\"")); out.append(decoded(args, arg.key)); out.append(STR("\">"));
    if (arg.type == kString) out.append(decoded(args, arg.value));
    else json_value(out, args, arg);
    out.append(STR("</atem:parameter>\n"));
  }
  out.append(STR("</atem:invoke>\n</atem:function_calls>"));
  return out.finish();
}

namespace {
Members object_members(Bytes source, Field field) {
  return field.type == kObject ? members(source, field.value.begin, field.value.length) : Members{STR(""), int(kObject), 0};
}

Members properties(Bytes schemas, Members tools, Bytes name) {
  for (Size i = 0; i < tools.count; ++i) {
    Members fn = function(schemas, tools[i]);
    if (equal(field_string(schemas, lookup(schemas, fn, LOOM_TEXT_JSON_KEY("name"))), name)) {
      Members parameters = object_members(schemas, lookup(schemas, fn, LOOM_TEXT_JSON_KEY("parameters")));
      return object_members(schemas, lookup(schemas, parameters, LOOM_TEXT_JSON_KEY("properties")));
    }
  }
  return {STR(""), int(kObject), 0};
}

// ATEM string values have no quotes. A string-capable parameter therefore
// preserves its exact spelling, even when its contents look like JSON.
bool accepts_text(Bytes schemas, Field schema) {
  if (schema.type != kObject) return true;
  Members fields = object_members(schemas, schema);
  Field type = lookup(schemas, fields, LOOM_TEXT_JSON_KEY("type"));
  if (type.type == kString) return equal(decoded(schemas, type.value), STR("string"));
  if (type.type == kArray) {
    Members choices = members(schemas, type.value.begin, type.value.length);
    for (Size i = 0; i < choices.count; ++i)
      if (equal(field_string(schemas, choices[i]), STR("string"))) return true;
    return false;
  }
  Field fixed = lookup(schemas, fields, LOOM_TEXT_JSON_KEY("const"));
  if (fixed.type >= 0) return fixed.type == kString;
  Field enumeration = lookup(schemas, fields, LOOM_TEXT_JSON_KEY("enum"));
  if (enumeration.type == kArray) {
    Members values = members(schemas, enumeration.value.begin, enumeration.value.length);
    for (Size i = 0; i < values.count; ++i)
      if (values[i].type == kString) return true;
    return false;
  }
  Field alternatives = lookup(schemas, fields, LOOM_TEXT_JSON_KEY("anyOf"));
  if (alternatives.type != kArray) alternatives = lookup(schemas, fields, LOOM_TEXT_JSON_KEY("oneOf"));
  if (alternatives.type == kArray) {
    Members values = members(schemas, alternatives.value.begin, alternatives.value.length);
    for (Size i = 0; i < values.count; ++i)
      if (accepts_text(schemas, values[i])) return true;
    return false;
  }
  return true;
}

struct Cursor {
  // Sampled suffix beginning at the first tool recipient.
  Bytes source;
  // Next unread byte within the suffix.
  Size offset;
  // A token limit permits an incomplete final call.
  bool truncated;
  // Message controls rebased to the tool suffix.
  text::output::Controls controls;
  // First control still owned by this parser.
  Size index;

  // Return the start of the consumed token, or -1 for a truncated tail.
  // The message token ends a recipient. Other controls must be adjacent.
  Size control(ChatToken expected) {
    if (index == controls.count()) {
      require(truncated, STR("Missing Muse ATEM message token"));
      return -1;
    }
    const auto token = controls[index++];
    require(token.id == expected &&
                (expected == Message ? token.begin >= offset : token.begin == offset),
            STR("Unexpected Muse ATEM message token"));
    offset = token.end;
    return token.begin;
  }

  bool take(Bytes marker) {
    if (matches(source, offset, marker)) {
      offset += length(marker);
      return true;
    }
    const Size left = length(source) - offset;
    bool prefix = left < length(marker) && compare(source, {offset, left}, marker, {0, left}) == 0;
    require(truncated && prefix, STR("Unexpected marker in Muse ATEM tool call"));
    return false;
  }
  // A complete delimiter owns the next position. On truncation the caller
  // discards only the invocation under construction.
  bool until(Bytes delimiter, Slice& span) {
    Size end = find(source, offset, delimiter);
    if (end == length(source)) {
      require(truncated, STR("Unterminated Muse ATEM tool call"));
      return false;
    }
    span = {offset, end - offset};
    offset = end + length(delimiter);
    return true;
  }
  void space() { offset = skip_space(source, offset); }
};

bool invocation(Cursor& input, Bytes schemas, Members tools, Writer& out, bool separator) {
  if (!input.take(STR(" to="))) return false;
  const Size begin = input.offset;
  const Size message = input.control(Message);
  if (message < 0) return false;
  Bytes name = bytes_range(input.source, begin, message - begin);
  require(length(name) != 0, STR("Empty Muse ATEM recipient"));
  if (!input.take(STR("<atem:function_calls>"))) return false;
  input.space();
  Slice invoked;
  if (!input.take(STR("<atem:invoke name=\"")) || !input.until(STR("\">"), invoked)) return false;
  require(equals_range(input.source, invoked, name), STR("ATEM recipient and invoked function names differ"));
  Members fields = properties(schemas, tools, name);
  Writer args = writer(96);
  args.put('{');
  input.space();
  Bytes prefix = STR("<atem:parameter name=\"");
  bool more = false;
  while (matches(input.source, input.offset, prefix)) {
    input.offset += length(prefix);
    Slice key, value;
    if (!input.until(STR("\">"), key) || !input.until(STR("</atem:parameter>"), value)) return false;
    if (more) args.put(',');
    more = true;
    quote(args, input.source, key); args.put(':');
    Bytes prop = bytes_range(input.source, key.begin, key.length);
    if (accepts_text(schemas, lookup(schemas, fields, prop))) quote(args, input.source, value);
    else args.append(compact(bytes_range(input.source, value.begin, value.length)));
    input.space();
  }
  if (input.truncated && text::marker::matches(input.source, at(input.offset), prefix, true)) return false;
  if (!input.take(STR("</atem:invoke>"))) return false;
  input.space();
  if (!input.take(STR("</atem:function_calls>"))) return false;
  input.space();
  const Size end = input.index == input.controls.count()
                       ? length(input.source)
                       : input.controls[input.index].begin;
  require(input.offset == end, STR("Unexpected data in Muse ATEM message"));
  args.put('}');
  if (separator) out.put(',');
  out.append(STR("{\"type\":\"function\",\"function\":{\"name\":"));
  quote_text(out, name); out.append(STR(",\"arguments\":"));
  quote_text(out, args.finish()); out.append(STR("}}"));
  return true;
}
}  // namespace

[[loom::symbol("muse.atem.parse")]]
Bytes parse_calls(Bytes schemas, Bytes response, Bytes records, Size truncated,
                  Size origin) {
  if (length(response) == 0) return STR("[]");
  Members tools = members(schemas, 0, length(schemas));
  Cursor input{response, 0, truncated != 0, {records, origin}, 0};
  Writer out = writer(160);
  out.put('[');
  bool more = false;
  while (input.offset < length(response)) {
    if (more && (input.control(EndMessage) < 0 || input.control(Start) < 0 ||
                 !input.take(STR("assistant")))) break;
    if (!invocation(input, schemas, tools, out, more)) break;
    more = true;
  }
  out.put(']');
  return out.finish();
}
}  // namespace muse
