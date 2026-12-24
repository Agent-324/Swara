"""Encoder safeguards that run without speech, CUDA or ONNX model files."""

import unittest
from unittest.mock import patch

import acoustic_panel
import shruti_review as review
from acoustic_eval import rank
from acoustic_ml import Features, teacher


class AcousticTests(unittest.TestCase):
    def test_teacher_retains_all_legal_prefixes(self):
        ids = {"അ": 1, "▁": 2, "▁a": 3, "▁app": 4, "▁ആ": 5}
        sequence, positions, labels = teacher(ids, "അ APP ആ")
        self.assertEqual(sequence, [1, 4, 5])
        self.assertEqual(positions, [2, 3])
        self.assertEqual(labels, [[3, 4], [5]])

    def test_no_test_or_tamil_training(self):
        for lang, split in (("ml", "test"), ("ta", "train"), ("ml", "dev")):
            with self.assertRaises(ValueError):
                Features.extract(None, {"lang": lang, "split": split})

    def test_previously_trained_speakers_never_become_test(self):
        row = {"lang": "ml", "speaker": "a", "split": "train", "sha": "a"}
        with patch.object(acoustic_panel, "history", return_value=[row]):
            self.assertEqual(acoustic_panel.checked([row]), [row])
            with self.assertRaises(ValueError):
                acoustic_panel.checked([dict(row, sha="b", split="test")])
            with self.assertRaises(ValueError):
                acoustic_panel.checked([row, dict(row, speaker="b", split="test")])

    def test_checkpoint_ranking_penalizes_extra_english_on_controls(self):
        def score(hits, latin):
            return [
                {"hits": hits, "wer": 1, "latin": hits},
                {"latin": latin, "wer": 1},
                {},
            ]

        scores = {"stock": score(2, 0), "ok": score(3, 0), "extra": score(4, 1)}
        self.assertLess(rank(scores, "ok"), rank(scores, "extra"))

    def test_packs_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            review.configure(["--ml-encoder", "--ml-adapted"])
        with patch.object(review, "ENCODER", True):
            self.assertEqual(review.pack("ml"), review.ROOT / "ml-encoder")
            self.assertEqual(review.pack("ta"), review.ROOT / "ta")
            self.assertEqual(review.pack("hi"), review.ROOT / "hi")
