# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exercise projected tool declarations with the text service and its JSON reader."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECKER = Path(sys.argv.pop(1)).resolve()
CONTROL = Path(sys.argv.pop(1)).resolve()


class ToolFunctionsTest(unittest.TestCase):
    def test_rendered_prompt_and_tokens(self):
        cases = (
            ("[]", "[]"),
            (
                '[{"type":"function","function":{ "name":"read" }},{"name":"write"}]',
                '[{ "name":"read" }|{"name":"write"}]',
            ),
            (
                r'[{"function":{"name":"first"},"func\u0074ion":{"name":"last"}}]',
                '[{"name":"last"}]',
            ),
            (
                r'[{"other":{"function":"nested"},"name":"outer"}]',
                '[{"other":{"function":"nested"},"name":"outer"}]',
            ),
            ('[{"function":""},{"function":null}]', "[|null]"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = root / "tokenizer.json"
            vocab = {chr(i): i for i in range(128)}
            tokenizer.write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": []}}))
            for tools, framed in cases:
                with self.subTest(tools=tools):
                    request = root / "request.json"
                    request.write_text('{"model":"portable-chat","messages":[{"role":"user","content":"x"}],"tools":' + tools + '}')
                    report = subprocess.check_output(
                        [str(CHECKER), f"--control={CONTROL}", f"--tokenizer={tokenizer}", f"--request={request}"],
                        text=True,
                    )
                    rendered = json.loads(report)
                    expected = framed + "user: x\nassistant: "
                    self.assertEqual(rendered["prompt"], expected)
                    self.assertEqual(rendered["tokens"], list(map(ord, expected)))


if __name__ == "__main__":
    unittest.main()
