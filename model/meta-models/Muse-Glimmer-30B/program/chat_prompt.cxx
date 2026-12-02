// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/meta-models/Muse-Glimmer-30B/program/atem.h"
#include "program/text/tool_calls.h"

namespace muse {
using namespace text::json;
#define STR(value) loom::buffer::root(loom::buffer::constant(value))
[[loom::import("input", "require")]] void require(int condition, Bytes message);
[[loom::symbol("text.bytes.range")]] Bytes bytes_range(Bytes source, Size position, Size count);
namespace {
Bytes get_string(Bytes source, Field field) {
  return field.type == kString ? decoded(source, field.value) : STR("");
}

Field option(Bytes source, Members options, Members root, auto key) {
  Field selected = lookup(source, options, key);
  return selected.type < 0 ? lookup(source, root, key) : selected;
}

Bytes content(Bytes source, Field field) {
  if (field.type == kString) return decoded(source, field.value);
  if (field.type != kArray) return STR("");
  Members parts = members(source, field.value.begin, field.value.length);
  Writer out = writer(96);
  for (Size i = 0; i < parts.count; ++i) {
    Field part = parts[i];
    Members fields = members(source, part.value.begin, part.value.length);
    Bytes kind = get_string(source, lookup(source, fields, LOOM_TEXT_JSON_KEY("type")));
    require(equal(kind, STR("text")), STR("Pixel input requires a Muse vision registration"));
    out.append(get_string(source, lookup(source, fields, LOOM_TEXT_JSON_KEY("text"))));
  }
  return out.finish();
}

// The publisher accepts four spellings of “effort” and treats an existing
// strength directive case-insensitively. Other text retains its original bytes.
bool system_content(Writer& out, Bytes value) {
  Size size = length(value), copied = 0;
  bool given = false;
  for (Size p = 0; p + 16 <= size; ++p) {
    Byte b = byte(value, p);
    if (b != 'r' && b != 'R') continue;
    Bytes match = STR("reasoning strength");
    if (p + length(match) <= size) {
      bool same = true;
      for (Size j = 0; j < length(match); ++j) {
        Byte c = byte(value, p + j);
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != byte(match, j)) { same = false; break; }
      }
      if (same) given = true;
    }
    Bytes replacement = STR("");
    if (equals_range(value, {p, 16}, STR("Reasoning effort"))) replacement = STR("Reasoning strength");
    else if (equals_range(value, {p, 16}, STR("Reasoning Effort"))) replacement = STR("Reasoning Strength");
    else if (equals_range(value, {p, 16}, STR("reasoning effort"))) replacement = STR("reasoning strength");
    else if (equals_range(value, {p, 16}, STR("REASONING EFFORT"))) replacement = STR("REASONING STRENGTH");
    if (!length(replacement)) continue;
    out.append(value, {copied, p - copied}); out.append(replacement);
    copied = p + 16; p = copied - 1; given = true;
  }
  out.append(value, {copied, size - copied});
  return given;
}

void system_message(Writer& out, Bytes value, Bytes strength, Bytes schema, ToolDefinitions tools) {
  out.append(STR("<|start|>system<|message|>"));
  if (!system_content(out, value)) {
    out.append(STR("\n\nReasoning strength: ")); out.append(strength); out.put('.');
  }
  out.append(schema); out.append(tools.definitions); out.append(STR("\n\n"));
  out.append(tools.recipients); out.append(STR("<|eot|>"));
}

Bytes message_role(Bytes source, Field entry) {
  Members fields = members(source, entry.value.begin, entry.value.length);
  return get_string(source, lookup(source, fields, LOOM_TEXT_JSON_KEY("role")));
}

void historical_calls(Writer& out, Writer& names, Bytes source, Members calls, bool continues) {
  for (Size i = 0; i < calls.count; ++i) {
    Field entry = calls[i];
    Members call = members(source, entry.value.begin, entry.value.length);
    Field fn = lookup(source, call, LOOM_TEXT_JSON_KEY("function"));
    require(fn.type == kObject, STR("ATEM historical call needs a function"));
    Members args = members(source, fn.value.begin, fn.value.length);
    Field name = lookup(source, args, LOOM_TEXT_JSON_KEY("name"));
    Field input = lookup(source, args, LOOM_TEXT_JSON_KEY("arguments"));
    require(name.type == kString && name.value.length && input.type == kString, STR("ATEM historical call needs a function name and JSON arguments"));
    text::tools::remember(names, lookup(source, call, LOOM_TEXT_JSON_KEY("id")), name);
    out.append(render_call(decoded(source, name.value), decoded(source, input.value)));
    out.append(i + 1 < calls.count || continues ? STR("<|eom|>") : STR("<|eot|>"));
  }
}
}  // namespace

[[loom::symbol("muse.chat.prompt")]] Bytes prompt(Bytes request, Bytes schemas) {
  Members root = members(request, 0, length(request));
  Field opts = lookup(request, root, LOOM_TEXT_JSON_KEY("chat_template_kwargs"));
  Members options = opts.type == kObject ? members(request, opts.value.begin, opts.value.length) : Members{STR(""), 2, 0};
  Field level = option(request, options, root, LOOM_TEXT_JSON_KEY("reasoning_strength"));
  if (level.type < 0 || level.type == kNull) level = option(request, options, root, LOOM_TEXT_JSON_KEY("reasoning_effort"));
  Bytes effort = get_string(request, level);
  if (!length(effort)) effort = STR("high");
  Field descriptions = option(request, options, root, LOOM_TEXT_JSON_KEY("tool_namespace_descriptions"));
  Bytes ns = descriptions.type == kObject ? bytes_range(request, descriptions.value.begin, descriptions.value.length) : STR("{}");
  auto tools = tool_definitions(schemas, ns);
  Bytes format = STR("");
  Field response = option(request, options, root, LOOM_TEXT_JSON_KEY("response_format"));
  if (response.type == kObject) {
    Members fields = members(request, response.value.begin, response.value.length);
    if (equal(get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("type"))), STR("json_schema"))) {
      Field spec = lookup(request, fields, LOOM_TEXT_JSON_KEY("json_schema"));
      require(spec.type == kObject, STR("response_format.json_schema must be an object"));
      Members descriptor = members(request, spec.value.begin, spec.value.length);
      Field schema = lookup(request, descriptor, LOOM_TEXT_JSON_KEY("schema"));
      require(schema.type == kObject, STR("response_format needs a schema object"));
      Writer suffix = writer(128);
      suffix.append(STR("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: "));
      suffix = write_value(suffix, request, schema.value, schema.type, KeyOrder::source, Spacing::spaced);
      format = suffix.finish();
    }
  }
  Field history = lookup(request, root, LOOM_TEXT_JSON_KEY("messages"));
  Members list = members(request, history.value.begin, history.value.length);
  Writer out = writer(256), names = writer(64);
  out.append(STR("<|begin_of_text|>"));
  bool system = false;
  for (Size i = 0; i < list.count; ++i) {
    if (equal(message_role(request, list[i]), STR("system"))) { system = true; break; }
  }
  if (!system) {
    Writer header = writer(110);
    Bytes cutoff = get_string(request, option(request, options, root, LOOM_TEXT_JSON_KEY("knowledge_cutoff")));
    Bytes date = get_string(request, option(request, options, root, LOOM_TEXT_JSON_KEY("current_date")));
    header.append(STR("You are a helpful AI assistant.\nKnowledge cutoff: "));
    header.append(length(cutoff) ? cutoff : STR("2026-01-04")); header.put('.');
    if (length(date)) { header.append(STR("\nCurrent date: ")); header.append(date); header.put('.'); }
    system_message(out, header.finish(), effort, format, tools);
  }
  for (Size i = 0; i < list.count; ++i) {
    Field entry = list[i];
    Members fields = members(request, entry.value.begin, entry.value.length);
    Bytes role = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("role")));
    Bytes body = content(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("content")));
    if (equal(role, STR("system"))) {
      system_message(out, body, effort, format, tools);
    } else if (equal(role, STR("user"))) {
      out.append(STR("<|start|>user<|message|>")); out.append(body); out.append(STR("<|eot|>"));
    } else if (equal(role, STR("tool"))) {
      Bytes name = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("name")));
      if (!length(name)) {
        Bytes id = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("tool_call_id")));
        name = text::tools::resolve_name(request, names, id);
        if (!length(name)) name = id;
      }
      out.append(STR("<|start|>tool ")); out.append(name); out.append(STR("<|message|><tool_output name=\""));
      out.append(name); out.append(STR("\">\n")); out.append(body); out.append(STR("\n</tool_output><|eot|>"));
    } else {
      require(equal(role, STR("assistant")), STR("Unknown Muse chat role"));
      Bytes thought = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("reasoning_content")));
      if (length(thought)) { out.append(STR("<|start|>assistant to=self<|message|>")); out.append(thought); out.append(STR("<|eom|>")); }
      Field raw_calls = lookup(request, fields, LOOM_TEXT_JSON_KEY("tool_calls"));
      Members calls = raw_calls.type == kArray ? members(request, raw_calls.value.begin, raw_calls.value.length) : Members{STR(""), 3, 0};
      if (calls.count) {
        bool next_assistant = i + 1 < list.count && equal(message_role(request, list[i + 1]), role);
        historical_calls(out, names, request, calls, next_assistant);
      } else {
        Bytes recipient = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("recipient")));
        if (!length(recipient)) recipient = STR("user");
        Field end = lookup(request, fields, LOOM_TEXT_JSON_KEY("end_turn"));
        bool close = end.type == 4 || (end.type != 5 && equal(recipient, STR("user")));
        out.append(STR("<|start|>assistant to=")); out.append(recipient); out.append(STR("<|message|>"));
        out.append(body); out.append(close ? STR("<|eot|>") : STR("<|eom|>"));
      }
    }
  }
  return out.finish();
}
}  // namespace muse
