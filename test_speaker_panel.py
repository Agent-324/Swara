"""Evaluation checks use synthetic references and never require the gated sets."""

import unittest
from unittest.mock import patch

import numpy as np

from run_speakers import run
from score_speakers import score, versions
from speaker_panel import consensus


class SpeakerScoringTests(unittest.TestCase):
    def test_english_consensus_counts_repetitions(self):
        refs = ["{call} {call} {team}", "{Call} {call}", "{call} {meet}"]
        self.assertEqual(consensus(refs), {"call": 2})

    def test_adjacent_terms_preserve_untagged_context(self):
        ref = "ഇന്ന് വീഡിയോ കോൾ {video} {call} ഉണ്ട്"
        self.assertEqual(versions(ref)[1], "ഇന്ന് video call ഉണ്ട്")
        row = {"lang": "ml", "refs": [ref] * 3}
        for text in ("ഇന്ന് video call ഉണ്ട്", "ഇന്ന് വീഡിയോ കോൾ ഉണ്ട്"):
            scores = score(row, text)
            self.assertEqual(scores["wer"], 0)
            self.assertEqual(scores["cer"], 0)
            self.assertEqual(scores["both"], "video" in text)

    def test_events_are_excluded_from_english_counts(self):
        row = {"lang": "ta", "split": "extra", "refs": ["இன்று {ugh} {tsk} சந்திப்போம்"]}
        scores = score(row, "இன்று சந்திப்போம்")
        self.assertEqual(scores["total"], 0)
        self.assertEqual(scores["wer"], 0)
        self.assertFalse(scores["mixed"])

    @patch("run_speakers.audio", return_value=np.zeros(1280, dtype="f"))
    def test_changed_recording_fails_before_inference(self, _audio):
        with self.assertRaisesRegex(ValueError, "differs"):
            run("smart", {"id": "test", "sha": "invalid"})
