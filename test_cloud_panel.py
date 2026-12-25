"""Offline checks for the opt-in public benchmarks."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import online_google as google
from cloud_report import matched, read, script_scores


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.object(google, "OUT", self.root))

    def test_require_generated_wave(self):
        wav = self.root / "synthetic-2.wav"
        wav.write_bytes(b"synthetic")
        ledger = self.root / f"tts-{google.TTS}.jsonl"
        ledger.write_text(
            json.dumps(
                {"id": 2, "sha256": hashlib.sha256(wav.read_bytes()).hexdigest()}
            )
        )
        self.assertEqual(wav, google.fixture(2))
        wav.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            google.fixture(2)

    def test_quota_stops_suite_without_logging_server_message(self):
        error = HTTPError("https://example.invalid", 429, "sensitive", {}, None)
        with (
            patch.object(google, "generate", side_effect=error) as call,
            patch("builtins.print") as log,
        ):
            self.assertFalse(google.run("dummy", "mt", google.LITE, [1, 2]))
            call.assert_called_once()
            self.assertNotIn("sensitive", str(log.call_args))
        self.assertFalse(list(self.root.iterdir()))

    def test_context_and_resume(self):
        with (
            patch.object(google, "generate", return_value=[{"text": "ok"}]) as call,
            patch("sys.stdout"),
        ):
            for _ in range(2):
                self.assertTrue(google.run("dummy", "mt", google.LITE, [25]))
        self.assertEqual(call.call_count, 2)
        previous = google.CASES[24]["previous"]
        self.assertNotIn(previous, call.call_args_list[0].args[2][0]["text"])
        self.assertIn(previous, call.call_args_list[1].args[2][0]["text"])

    def test_matched_only_and_exclude_partial_and_context(self):
        path = self.root / "a.jsonl"
        cases = [
            {"id": 1, "output": "first"},
            {"id": 1, "output": "context", "context": True},
            {"id": 2, "output": "cut", "partial": True},
            {"id": 3, "output": "third"},
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in cases))
        rows = read(path)
        self.assertEqual(rows[1]["output"], "first")
        self.assertEqual(matched({"a": rows, "b": {1: {}, 2: {}}}, [1, 2, 3]), [1])

    def test_script_scores_separate_romanization_and_repeated_words(self):
        rows = {
            2: {"output": "ഞാൻ link link"},
            5: {"output": "meeting cancel online"},
            10: {"output": "150"},
        }
        self.assertEqual(script_scores(rows), (1, 2, 4, 5))
