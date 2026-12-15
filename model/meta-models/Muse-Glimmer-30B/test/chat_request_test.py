# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""ATEM transcripts and tool use through the released text service interface."""
import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

CHECKER = Path(sys.argv.pop(1)).resolve()
CARD = Path(sys.argv.pop(1)).absolute()
NAME = "weather.lookup"
PARAMETERS = {"type": "object", "properties": {
    "city": {"type": ["string", "null"]}, "days": {"type": "integer"},
    "units": {"oneOf": [{"type": "array"}, {"type": "object"}]}}}
WEATHER = {"type": "function", "function": {"name": NAME, "description": "Weather.", "parameters": PARAMETERS}}
USER = {"role": "user", "content": "Get the forecast."}
EOM, START, MESSAGE = 200007, 200022, 200023
SPECIAL = {"<|eom|>": EOM, "<|eot|>": 200008, "<|start|>": START, "<|message|>": MESSAGE,
           "<|image_start|>": 200080, "<|image_end|>": 200081, "<|patch|>": 200092}
SEP = "<|eom|><|start|>assistant"
SEPARATOR = [EOM, START, *map(ord, "assistant")]
HEADER = " to=weather.lookup<|message|>"
CALL = HEADER + '<atem:function_calls>\n<atem:invoke name="weather.lookup">\n'
END = '</atem:invoke>\n</atem:function_calls>'


def message(recipient, body):
    return [*map(ord, " to=" + recipient), MESSAGE, *map(ord, body)]


def invocation(call):
    return message(NAME, call.removeprefix(HEADER))


class ChatRequestTest(unittest.TestCase):
    def setUp(self):
        files = tempfile.TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.files = Path(files.name)
        vocab = {chr(i): i for i in range(128)}
        specials = [{"id": token, "content": name, "special": True,
                     "single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
                    for name, token in SPECIAL.items()]
        vocab.update({row["content"]: row["id"] for row in specials})
        (self.files / "tokenizer.json").write_text(json.dumps({
            "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": specials}))

    def request(self, messages, *, tools=(), response=None, chunk=1, truncated=False, error=None, **options):
        body = {"model": "Muse-Glimmer-30B", "messages": messages, "tools": tools, **options}
        (self.files / "request.json").write_text(json.dumps(body))
        command = [str(CHECKER), f"--model={CARD}", f"--tokenizer={self.files}/tokenizer.json",
                   f"--request={self.files}/request.json", "--capacity=16384", f"--response_chunk_size={chunk}"]
        if response is not None:
            sample = self.files / "response.i32"
            sample.write_bytes(struct.pack(f"<{len(response)}i", *response))
            command += [f"--response_tokens={sample}", f"--response_truncated={str(truncated).lower()}"]
        proc = subprocess.run(command, text=True, capture_output=True)
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_system_and_recipient_channels(self):
        state = self.request([USER], reasoning_effort="low", chat_template_kwargs={"current_date": "2026-11-30"},
                             response=message("self", "working") + SEPARATOR + message("user", "fine"))
        self.assertEqual(state["prompt"], "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant."
                         "\nKnowledge cutoff: 2026-01-04.\nCurrent date: 2026-11-30.\n\nReasoning strength: low."
                         '\n\n# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Get the forecast.<|eot|><|start|>assistant')
        self.assertEqual((state["reasoning_content"], state["content"], state["tool_calls"]), ("working", "fine", []))

    def test_control_identity_and_history(self):
        example = SEP + " to=self<|message|>quoted"
        response = message("self", "work") + SEPARATOR + message("user", example)
        for chunk in (1, 7, 0):
            state = self.request([USER], response=response, chunk=chunk)
            self.assertEqual(state["content"], example)
            self.assertEqual(state["reasoning_content"], "work")
            self.assertEqual(state["tool_calls"], [])
        self.assertTrue(state["reusable"])
        self.assertTrue(state["checkpoint"].endswith(
            " to=self<|message|>work" + SEP + " to=user<|message|>" + example))

    def test_sampling_defaults_and_request_override(self):
        default = self.request([USER])
        self.assertIn("Reasoning strength: high.", default["prompt"])
        temperature, probability, choices = struct.unpack_from("<ffi", bytes(default["request_options"]))
        self.assertEqual((temperature, choices), (1.0, 64))
        self.assertAlmostEqual(probability, 0.95)
        override = self.request([USER], temperature=0, top_k=1)
        temperature, probability, choices = struct.unpack_from("<ffi", bytes(override["request_options"]))
        self.assertEqual((temperature, choices), (0.0, 1))
        self.assertAlmostEqual(probability, 0.95)

    def test_schemas_typed_parallel_calls_and_replayed_results(self):
        args = {"city": " 007 ", "days": 2, "units": ["C", "F"]}
        first = CALL + '<atem:parameter name="city"> 007 </atem:parameter>\n<atem:parameter name="days">2</atem:parameter>\n<atem:parameter name="units">["C", "F"]</atem:parameter>\n' + END
        second = CALL + END
        state = self.request([{"role": "system", "content": "Reasoning effort: medium."}, USER],
                             tools=[WEATHER], response=invocation(first) + SEPARATOR + invocation(second))
        self.assertIn("Reasoning strength: medium.\n\nIn this environment", state["prompt"])
        self.assertIn('"parameters": ' + json.dumps(PARAMETERS) + '}', state["prompt"])
        self.assertIn('# Valid recipients: "self", "weather.*", "user".', state["prompt"])
        calls = state["tool_calls"]
        self.assertEqual([(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls],
                         [(NAME, args), (NAME, {})])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        replay = self.request([USER, {"role": "assistant", "tool_calls": calls},
                               {"role": "tool", "tool_call_id": calls[1]["id"], "content": "20 C"}], tools=[WEATHER])
        self.assertIn("<|start|>assistant" + first + SEP + second + "<|eot|>", replay["prompt"])
        self.assertIn('<|start|>tool weather.lookup<|message|><tool_output name="weather.lookup">\n20 C\n</tool_output><|eot|>', replay["prompt"])

    def test_tool_replies_and_projected_media_share_the_same_history(self):
        def photo(width):
            header = f"P7\nWIDTH {width}\nHEIGHT 28\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n".encode()
            data = base64.b64encode(header + bytes([20, 80, 100]) * (width * 28)).decode()
            return {"type": "image_url", "image_url": {"url": "data:image/x-portable-arbitrarymap;base64," + data}}

        calls = [{"id": identity, "type": "function", "function": {"name": name, "arguments": "{}"}}
                 for identity, name in [("a", "map.place"), ("b", NAME)]]
        messages = [{"role": "user", "content": [{"type": "text", "text": "Literal <|patch|>"}, photo(28)]},
                    {"role": "assistant", "tool_calls": calls, "reasoning_content": "Compare both."},
                    {"role": "tool", "tool_call_id": "b", "content": [photo(56)]},
                    {"role": "tool", "tool_call_id": "a", "content": "London"}]
        state = self.request(messages)
        self.assertIn('tool weather.lookup<|message|><tool_output name="weather.lookup">\n<|image_start|>', state["prompt"])
        self.assertIn('tool map.place<|message|><tool_output name="map.place">\nLondon', state["prompt"])
        starts = [i + 1 for i, token in enumerate(state["tokens"]) if token == SPECIAL["<|image_start|>"]]
        self.assertEqual(state["media_spans"], [[0, starts[0], 1], [1, starts[1], 2]])
        self.assertEqual(state["tokens"].count(SPECIAL["<|patch|>"]), 4)

    def test_tool_suffix_after_reasoning(self):
        value = "<|message|>" + SEP
        call = CALL + '<atem:parameter name="city">' + value + '</atem:parameter>' + END
        response = message("self", "thinking") + SEPARATOR + invocation(call)
        state = self.request([USER], tools=[WEATHER], response=response)
        self.assertEqual((state["reasoning_content"], state["content"]), ("thinking", ""))
        [record] = state["tool_calls"]
        self.assertEqual(json.loads(record["function"]["arguments"]), {"city": value})

    def test_truncated_and_mismatched_call(self):
        first = invocation(CALL + END)
        for tail in ([EOM], SEPARATOR, SEPARATOR + invocation(CALL + '<atem:param')):
            state = self.request([USER], tools=[WEATHER], response=first + tail, truncated=True)
            self.assertEqual(len(state["tool_calls"]), 1)
        bad = CALL.replace('name="weather.lookup"', 'name="bad"') + END
        self.request([USER], tools=[WEATHER], response=invocation(bad),
                     error="recipient and invoked function names differ")
        self.request([USER], tools=[WEATHER], response=first + list(map(ord, SEP)) + first,
                     error="Unexpected data in Muse ATEM message")

if __name__ == "__main__":
    unittest.main()
