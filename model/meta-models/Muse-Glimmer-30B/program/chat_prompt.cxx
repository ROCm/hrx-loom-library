// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "model/meta-models/Muse-Glimmer-30B/program/atem.h"
#include "model/meta-models/Muse-Glimmer-30B/program/chat_media.h"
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

void system_suffix(Writer& out, Bytes schema, ToolDefinitions tools) {
  out.append(schema); out.append(tools.definitions); out.append(STR("\n\n"));
  out.append(tools.recipients); out.append(STR("<|eot|>"));
}

void reasoning_line(Writer& out, Bytes strength) {
  out.append(STR("\n\nReasoning strength: ")); out.append(strength); out.put('.');
}

Bytes message_role(Bytes source, Field entry) {
  Members fields = members(source, entry.value.begin, entry.value.length);
  return get_string(source, lookup(source, fields, LOOM_TEXT_JSON_KEY("role")));
}

void remember_calls(Writer& names, Bytes source, Members fields) {
  Field raw = lookup(source, fields, LOOM_TEXT_JSON_KEY("tool_calls"));
  if (raw.type != kArray) return;
  Members calls = members(source, raw.value.begin, raw.value.length);
  for (Size i = 0; i < calls.count; ++i) {
    Field entry = calls[i];
    Members call = members(source, entry.value.begin, entry.value.length);
    Field function = lookup(source, call, LOOM_TEXT_JSON_KEY("function"));
    require(function.type == kObject, STR("ATEM historical call needs a function"));
    Members fields = members(source, function.value.begin, function.value.length);
    Field name = lookup(source, fields, LOOM_TEXT_JSON_KEY("name"));
    require(name.type == kString && name.value.length, STR("ATEM historical call needs a function name"));
    text::tools::remember(names, lookup(source, call, LOOM_TEXT_JSON_KEY("id")), name);
  }
}
}  // namespace

struct Prompt {
  // BOS and the generated system message when the history supplies none.
  Bytes prelude;
  // Read-only turn boundaries and template text indexed by message ordinal.
  Bytes context;
};

[[loom::symbol("muse.chat.plan")]] Prompt plan(Bytes request, Bytes schemas) {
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
  Writer prelude = writer(256), names = writer(64);
  prelude.append(STR("<|begin_of_text|>"));
  bool system = false;
  for (Size i = 0; i < list.count; ++i) {
    Field entry = list[i];
    Members fields = members(request, entry.value.begin, entry.value.length);
    if (equal(get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("role"))), STR("system"))) system = true;
    remember_calls(names, request, fields);
  }
  if (!system) {
    prelude.append(STR("<|start|>system<|message|>"));
    Bytes cutoff = get_string(request, option(request, options, root, LOOM_TEXT_JSON_KEY("knowledge_cutoff")));
    Bytes date = get_string(request, option(request, options, root, LOOM_TEXT_JSON_KEY("current_date")));
    prelude.append(STR("You are a helpful AI assistant.\nKnowledge cutoff: "));
    prelude.append(length(cutoff) ? cutoff : STR("2026-01-04")); prelude.put('.');
    if (length(date)) { prelude.append(STR("\nCurrent date: ")); prelude.append(date); prelude.put('.'); }
    reasoning_line(prelude, effort);
    system_suffix(prelude, format, tools);
  }
  Size directory = list.count * chat::message_record_bytes;
  Writer out = writer(directory + 128);
  out.used = directory;
  for (Size i = 0; i < list.count; ++i) {
    Field entry = list[i];
    Members fields = members(request, entry.value.begin, entry.value.length);
    Bytes role = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("role")));
    Size begin = out.used, body = begin, after_directive = begin;
    if (equal(role, STR("system"))) {
      out.append(STR("<|start|>system<|message|>"));
      body = out.used;
      reasoning_line(out, effort);
      after_directive = out.used;
      system_suffix(out, format, tools);
    } else if (equal(role, STR("user"))) {
      out.append(STR("<|start|>user<|message|>")); body = after_directive = out.used; out.append(STR("<|eot|>"));
    } else if (equal(role, STR("tool"))) {
      Bytes name = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("name")));
      if (!length(name)) {
        Bytes id = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("tool_call_id")));
        name = text::tools::resolve_name(request, names, id);
        if (!length(name)) name = id;
      }
      out.append(STR("<|start|>tool ")); out.append(name); out.append(STR("<|message|><tool_output name=\""));
      out.append(name); out.append(STR("\">\n")); body = after_directive = out.used; out.append(STR("\n</tool_output><|eot|>"));
    } else {
      require(equal(role, STR("assistant")), STR("Unknown Muse chat role"));
      Field raw_calls = lookup(request, fields, LOOM_TEXT_JSON_KEY("tool_calls"));
      Members calls = raw_calls.type == kArray ? members(request, raw_calls.value.begin, raw_calls.value.length) : Members{STR(""), 3, 0};
      if (calls.count) {
        bool next_assistant = i + 1 < list.count && equal(message_role(request, list[i + 1]), role);
        body = after_directive = out.used;
        out.append(next_assistant ? STR("<|eom|>") : STR("<|eot|>"));
      } else {
        Bytes recipient = get_string(request, lookup(request, fields, LOOM_TEXT_JSON_KEY("recipient")));
        if (!length(recipient)) recipient = STR("user");
        Field end = lookup(request, fields, LOOM_TEXT_JSON_KEY("end_turn"));
        bool close = end.type == 4 || (end.type != 5 && equal(recipient, STR("user")));
        out.append(STR("<|start|>assistant to=")); out.append(recipient); out.append(STR("<|message|>"));
        body = after_directive = out.used; out.append(close ? STR("<|eot|>") : STR("<|eom|>"));
      }
    }
    auto cuts = chat::message_bounds(loom::buffer::cast<Size>(out.output), i);
    cuts[0] = begin; cuts[1] = body; cuts[2] = after_directive; cuts[3] = out.used;
  }
  return {prelude.finish(), out.finish()};
}
}  // namespace muse
