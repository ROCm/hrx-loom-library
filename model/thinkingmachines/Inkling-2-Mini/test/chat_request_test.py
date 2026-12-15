# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Inkling function use through the native text service's streaming and history ABI."""

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

CHECKER = Path(sys.argv.pop(1)).resolve()
CARD = Path(sys.argv.pop(1)).absolute()
MODEL = "<|message_model|>"
END = "<|end_message|>"
STOP = "<|content_model_end_sampling|>"
THOUGHT = "<|content_thinking|>"
TEXT = "<|content_text|>"
INVOKE = "<|content_invoke_tool_json|>"
# Use the publisher IDs for framing and a tiny alphabet for ordinary text.
SPECIAL = {MODEL: 200001, TEXT: 200004, STOP: 200006, "<|unused_200007|>": 200007,
           THOUGHT: 200008, END: 200010, INVOKE: 200049}
USER = {"role": "user", "content": "Inspect the records."}
READ = {
    "type": "function",
    "function": {
        "parameters": {
            "type": "object",
            "properties": {"z": {"type": "integer"}, "a": {"type": "string"}},
            "required": ["a", "z"],
        },
        "description": 'Read "a" or λ.\nUse its path.',
        "name": "read",
    },
}
EDIT = {"type": "function", "function": {"name": "edit"}}


def declaration(*tools):
    functions = [
        {"description": "", "parameters": {}, **tool["function"], "type": "function"}
        for tool in tools
    ]
    body = json.dumps(functions, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "<|message_system|>tool_declare<|content_xml|>" + body + END


def call(name, arguments):
    return MODEL + name + INVOKE + '{"name":"' + name + '","args":' + arguments + "}" + END


def literal(text):
    return [128 if char == "λ" else ord(char) for char in text]


def invocation(name, arguments):
    payload = '{"name":"' + name + '","args":' + arguments + "}"
    return [SPECIAL[MODEL], *literal(name), SPECIAL[INVOKE], *literal(payload), SPECIAL[END]]


def effort(level):
    return "<|message_system|>" + TEXT + "Thinking effort level: " + level + END


def history_call(identifier, name, arguments):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": arguments}}


class ChatRequestTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.tokenizer = self.directory / "tokenizer.json"
        vocab = {chr(index): index for index in range(128)}
        vocab["λ"] = 128
        vocab.update(SPECIAL)
        controls = [{"id": token, "content": name, "special": True, "normalized": False,
                     "single_word": False, "lstrip": False, "rstrip": False}
                    for name, token in SPECIAL.items()]
        self.tokenizer.write_text(json.dumps({
            "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": controls}))

    def run_request(self, messages, tools=(), response=None, chunk=1, truncated=False, error=None, capacity=None, count_only=False, card=CARD, **options):
        request = self.directory / "request.json"
        request.write_text(json.dumps({"model": "Inkling-2-Mini", "tools": tools, "messages": messages, **options}))
        command = [
            str(CHECKER),
            f"--model={card}",
            f"--tokenizer={self.tokenizer}",
            f"--request={request}",
            f"--response_chunk_size={chunk}",
            f"--response_truncated={str(truncated).lower()}",
        ]
        if capacity is not None:
            command.append(f"--capacity={capacity}")
        if count_only:
            command.append("--count_only=true")
        if response is not None:
            sample = self.directory / "response.i32"
            sample.write_bytes(struct.pack(f"<{len(response)}i", *response))
            command.append(f"--response_tokens={sample}")
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return None
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_rendered_prompt_exact_fit_and_count_only(self):
        messages = [{"role": "user", "content": "λx " * 300}]
        prepared = self.run_request(messages)
        expected = [*literal("<|message_system|>"), SPECIAL[TEXT], *literal("Thinking effort level: 0.9"),
                    SPECIAL[END], *literal("<|message_user|>"), SPECIAL[TEXT],
                    *literal(messages[0]["content"]), SPECIAL[END]]
        self.assertEqual(prepared["tokens"], expected)
        self.assertEqual(self.run_request(messages, capacity=len(expected))["tokens"], expected)
        self.run_request(messages, capacity=len(expected) - 1, error="input exceeds the available context size")
        measured = self.run_request(messages, capacity=1, count_only=True)
        self.assertEqual(measured["input_tokens"], len(expected))
        self.assertNotIn("tokens", measured)

    def test_declaration_history_and_id_only_results(self):
        args = '{"z":12, "a":{"z":3,"b":7}}'
        messages = [
            {"role": "system", "content": "System."}, USER,
            {"role": "assistant", "content": None, "reasoning_content": "Looking.",
             "tool_calls": [history_call("first", "read", args), history_call("second", "edit", "{}")]},
            {"role": "tool", "tool_call_id": "second", "content": [{"type": "text", "text": "Edited."}]},
            {"role": "tool", "tool_call_id": "first", "content": "Read."},
        ]
        calls = call("read", '{"a":{"z":3,"b":7},"z":12}') + call("edit", "{}")
        system = "<|message_system|>" + TEXT + "System." + END
        history = ("<|message_user|>" + TEXT + USER["content"] + END
                   + MODEL + THOUGHT + "Looking." + END + calls + STOP
                   + "<|message_tool|>edit" + TEXT + "Edited." + END
                   + "<|message_tool|>read" + TEXT + "Read." + END)
        self.assertEqual(self.run_request(messages)["prompt"], system + effort("0.9") + history)

        # Coding clients send developer instructions and replay reasoning and tool results.
        messages[0] = {**messages[0], "role": "developer"}
        state = self.run_request(messages, [READ, EDIT],
                                 chat_template_kwargs={"reasoning_effort": "minimal", "preserve_thinking": True})
        self.assertEqual(state["prompt"], declaration(READ, EDIT) + system + effort("0.1") + history)

    def test_streamed_calls_and_reasoning(self):
        args = json.dumps({"unexpected": 'a } "<|end_message|>"'}, separators=(",", ":"))
        response = [SPECIAL[MODEL], SPECIAL[THOUGHT], *literal("Thinking."), SPECIAL[END],
                    *invocation("read", args), *invocation("edit", "{}")]
        for chunk in (1, 7, 0):
            # The caller handles undeclared functions and unexpected arguments.
            state = self.run_request([USER], [READ], response, chunk)
            self.assertEqual(state["reasoning_content"], "Thinking.")
            self.assertEqual(state["content"], "")
            calls = state["tool_calls"]
            self.assertEqual([item["function"]["name"] for item in calls], ["read", "edit"])
            self.assertNotEqual(calls[0]["id"], calls[1]["id"])
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), json.loads(args))

    def test_channels_and_literal_markers(self):
        example = END + call("read", "{}")
        response = [SPECIAL[MODEL], SPECIAL[THOUGHT], *literal("why λ"), SPECIAL[END],
                    SPECIAL[MODEL], SPECIAL[TEXT], *literal("Blue"), 200007,
                    *literal(example), SPECIAL[END]]
        for chunk in (1, 7, 0):
            state = self.run_request([USER], [READ], response, chunk)
            self.assertEqual(state["reasoning_content"], "why λ")
            self.assertEqual(state["content"], "Blue" + example)
            self.assertEqual(state["tool_calls"], [])

    def test_sampled_history_matches_the_echoed_assistant(self):
        response = [SPECIAL[MODEL], SPECIAL[THOUGHT], *literal("why"), SPECIAL[END],
                    SPECIAL[MODEL], SPECIAL[TEXT], *literal("Blue"), SPECIAL[END]]
        state = self.run_request([USER], response=response)
        self.assertTrue(state["reusable"])
        assistant = {"role": "assistant", "reasoning_content": "why", "content": "Blue"}
        replay = self.run_request([USER, assistant, USER])
        self.assertTrue(replay["prompt"].startswith(state["checkpoint"] + STOP))

    def test_escaped_call_name_and_replayed_arguments(self):
        arguments = r'{"text":"a\u003cb"}'
        payload = r'{"na\u006de":"r\u0065ad","ar\u0067s":' + arguments + "}"
        response = [SPECIAL[MODEL], *literal("read"), SPECIAL[INVOKE], *literal(payload), SPECIAL[END]]
        [parsed] = self.run_request([USER], [READ], response)["tool_calls"]
        self.assertEqual(parsed["function"], {"name": "read", "arguments": arguments})
        messages = [USER, {"role": "assistant", "tool_calls": [parsed]},
                    {"role": "tool", "tool_call_id": parsed["id"], "content": "done"}]
        self.assertIn(call("read", '{"text":"a<b"}'), self.run_request(messages, [READ])["prompt"])

    def test_last_decoded_member_supplies_the_call(self):
        payload = r'{"name":"edit","args":{},"na\u006de":"read","\u0061rgs":{"text":"λ"}}'
        response = [SPECIAL[MODEL], *literal("read"), SPECIAL[INVOKE], *literal(payload), SPECIAL[END]]
        [parsed] = self.run_request([USER], [READ], response, chunk=1)["tool_calls"]
        self.assertEqual(parsed["function"], {"name": "read", "arguments": '{"text":"λ"}'})

    def test_decoded_member_names(self):
        # Replace only the prompt entry point. The native JSON table, unescape,
        # request handling, and tokenizer come from the ordinary service.
        model = json.loads(CARD.read_bytes())
        program = model["programs"]["bytecode"]
        program["libraries"] = program["inputs"]
        program["inputs"] = ["request_member_prompt.loombc"]
        for name in program["inputs"] + program["libraries"]:
            shutil.copyfile(CARD.parent / name, self.directory / name)
        card = self.directory / "model.json"
        card.write_text(json.dumps(model))
        for fields, query, expected in (
            ({"\n": "newline"}, r"\n", "missing"),
            ({r"\n": "literal", "\n": "newline"}, r"\n", "literal"),
            ({r"\n": "literal", "\n": "newline"}, "\n", "newline"),
            ({"λ": "lambda", r"\u03bb": "spelling"}, r"\u03bb", "spelling"),
        ):
            with self.subTest(fields=fields, query=query):
                self.assertEqual(self.run_request([USER], card=card, query=query, **fields)["prompt"], expected)

    def test_final_partial_delimiter(self):
        for channel, key, fragment in [(TEXT, "content", "Blue <|con"), (THOUGHT, "reasoning_content", "work<|end_")]:
            with self.subTest(channel=key):
                response = [SPECIAL[MODEL], SPECIAL[channel], *literal(fragment)]
                state = self.run_request([USER], response=response, chunk=1, truncated=True)
                self.assertEqual(state[key], fragment)
                self.assertEqual(state["tool_calls"], [])

    def test_partial_frame_and_invalid_calls(self):
        raw = invocation("read", '{"a":"}{","z":7}')
        for suffix in (raw[:1], raw[:3], raw[:-1], raw[:-4]):
            state = self.run_request([USER], [READ], suffix, truncated=True)
            self.assertEqual(state["tool_calls"], [])
            state = self.run_request([USER], [READ], raw + suffix, truncated=True)
            self.assertEqual(len(state["tool_calls"]), 1)
        self.run_request([USER], [READ], raw[:-1] + literal(END), error="Incomplete Inkling tool invocation")
        self.run_request([USER], [READ], [SPECIAL[MODEL], *literal("edit"), *raw[1 + len("read"):]],
                         error="header and invocation names differ")
        self.run_request([USER, {"role": "tool", "tool_call_id": "unknown", "content": "x"}],
                         [READ], error="Unknown Inkling tool_call_id")


if __name__ == "__main__":
    unittest.main()
