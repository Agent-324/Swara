"""Offline checks without model files or a GPU."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audition
import numpy as np
from cases import panel
from score import corr, distance, normal


class TTSTests(unittest.TestCase):
    def test_balanced_panel(self):
        cases = list(panel())
        self.assertEqual(len({key for key, *_ in cases}), 32)
        langs = {
            "2": "ml",
            "3": "ml",
            "5": "ta",
            "7": "ta",
            "9": "hi",
            "10": "hi",
            "13": "en",
            "14": "en",
        }
        counts = Counter()
        for key, _, prompt, target in cases:
            self.assertTrue(prompt.strip() and target.strip())
            i, lang = key.split("-")
            if i in langs:
                counts[langs[i], lang] += 1
        self.assertEqual(
            counts,
            {
                (a, b): 2
                for a in ("ml", "ta", "hi", "en")
                for b in ("ml", "ta", "hi", "en")
                if a != b
            },
        )

    def test_text_normalization(self):
        self.assertEqual(normal("Book, NOW!"), "booknow")
        self.assertNotEqual(normal("का"), normal("क"))
        self.assertEqual(distance("one", "tone"), 1)
        self.assertEqual(distance("", "x"), 1)
        self.assertEqual(distance("தமிழ்", "தமிழ்"), 0)

    def test_contour(self):
        self.assertAlmostEqual(corr(np.arange(12), np.arange(22)), 1)
        self.assertAlmostEqual(corr(np.arange(12), np.arange(12)[::-1]), -1)
        self.assertEqual(corr(np.ones(12), np.arange(12)), 0)

    def test_local_player_contains_only_generated_paths(self):
        with TemporaryDirectory() as temp, patch.object(audition, "ROOT", Path(temp)):
            folder = Path(temp) / "dh-8-cuda-tf32"
            folder.mkdir()
            (folder / "times.jsonl").write_text('{"id":"2-en","ms":40,"seconds":1}')
            audition.build()
            html = (Path(temp) / "listen.html").read_text(encoding="utf8")
            self.assertNotIn("__PANEL__", html)
            self.assertIn("dh-8-cuda-tf32", html)
            self.assertNotIn("https://", html)
