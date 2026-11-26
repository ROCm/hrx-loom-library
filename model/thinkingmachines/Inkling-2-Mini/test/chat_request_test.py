# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Inkling function use through the native text service's streaming and history ABI."""

import json
from pathlib import Path
import shutil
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
        self.tokenizer.write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": []}}))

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
            sample = self.directory / "response.txt"
            sample.write_text(response)
            command.append(f"--response={sample}")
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
        expected = [128 if char == "λ" else ord(char) for char in prepared["prompt"]]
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
        response = MODEL + THOUGHT + "Thinking." + END + call("read", args) + call("edit", "{}")
        for chunk in (1, 7, 0):
            # The caller handles undeclared functions and unexpected arguments.
            state = self.run_request([USER], [READ], response, chunk)
            self.assertEqual(state["reasoning_content"], "Thinking.")
            self.assertEqual(state["content"], "")
            calls = state["tool_calls"]
            self.assertEqual([item["function"]["name"] for item in calls], ["read", "edit"])
            self.assertNotEqual(calls[0]["id"], calls[1]["id"])
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), json.loads(args))

    def test_visible_invocation_spelling(self):
        literal = MODEL + "read" + INVOKE + '{"name":"read","args":{}}'
        state = self.run_request([USER], [READ], MODEL + TEXT + literal + END)
        self.assertEqual(state["content"], literal)
        self.assertEqual(state["tool_calls"], [])

    def test_escaped_call_name_and_replayed_arguments(self):
        arguments = r'{"text":"a\u003cb"}'
        payload = r'{"na\u006de":"r\u0065ad","ar\u0067s":' + arguments + "}"
        response = MODEL + "read" + INVOKE + payload + END
        [parsed] = self.run_request([USER], [READ], response)["tool_calls"]
        self.assertEqual(parsed["function"], {"name": "read", "arguments": arguments})
        messages = [USER, {"role": "assistant", "tool_calls": [parsed]},
                    {"role": "tool", "tool_call_id": parsed["id"], "content": "done"}]
        self.assertIn(call("read", '{"text":"a<b"}'), self.run_request(messages, [READ])["prompt"])

    def test_last_decoded_member_supplies_the_call(self):
        payload = r'{"name":"edit","args":{},"na\u006de":"read","\u0061rgs":{"text":"λ"}}'
        response = MODEL + "read" + INVOKE + payload + END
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
                state = self.run_request([USER], response=MODEL + channel + fragment, chunk=1, truncated=True)
                self.assertEqual(state[key], fragment)
                self.assertEqual(state["tool_calls"], [])

    def test_partial_frame_and_invalid_calls(self):
        raw = call("read", '{"a":"}{","z":7}')
        for suffix in (raw[:12], raw[:-1], raw[:-len(END)-3]):
            state = self.run_request([USER], [READ], suffix, truncated=True)
            self.assertEqual(state["tool_calls"], [])
        self.run_request([USER], [READ], raw.replace('{"name":"read"', '{"name":"edit"'),
                         error="header and invocation names differ")
        self.run_request([USER, {"role": "tool", "tool_call_id": "unknown", "content": "x"}],
                         [READ], error="Unknown Inkling tool_call_id")


if __name__ == "__main__":
    unittest.main()
