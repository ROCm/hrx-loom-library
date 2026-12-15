# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Checks the response formats accepted by the Moonshine transcript oracle."""

import unittest

from transcription_check import check_transcript


class TranscriptionCheckTest(unittest.TestCase):
    def test_exact_transcript_with_and_without_timings(self):
        text = "Good day.\nHow are you?"
        self.assertEqual(check_transcript({"text": text}, text), text)
        response = {"text": text, "timings": {"service_ms": 1.5}}
        self.assertEqual(check_transcript(response, text), text)

    def test_changed_transcript(self):
        for text in ("Good day", "good day.", "Good day.\n", None):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(AssertionError, "expected transcript"),
            ):
                check_transcript({"text": text, "timings": {}}, "Good day.")

    def test_unexpected_response(self):
        for response in (
            "Good day.",
            {"timings": {}},
            {"text": "Good day.", "extra": True},
            {"text": "Good day.", "timings": {}, "error": "failed"},
        ):
            with (
                self.subTest(response=response),
                self.assertRaisesRegex(AssertionError, "unexpected transcription"),
            ):
                check_transcript(response, "Good day.")

    def test_malformed_timings(self):
        for timings in (None, [], 0, "fast"):
            with (
                self.subTest(timings=timings),
                self.assertRaisesRegex(AssertionError, "timings object"),
            ):
                check_transcript({"text": "Good day.", "timings": timings}, "Good day.")


if __name__ == "__main__":
    unittest.main()
