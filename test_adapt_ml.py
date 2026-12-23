"""No model weights, speech data or training-only dependencies required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import shruti_review
from adapt_eval import VARIANTS, choose, evaluate
from adapt_ml import english_starts, fit
from adapt_panel import audit, reference


class AdaptationTests(unittest.TestCase):
    def test_private_partitions(self):
        row = {"lang": "ml", "split": "train", "speaker": "s", "sha": "a"}
        second = dict(row, sha="b")
        audit([row, second], [])
        for other in (
            dict(second, split="dev"),
            dict(second, split="test"),
            dict(second, lang="ta"),
            dict(row, speaker="t"),
        ):
            with self.assertRaises(ValueError):
                audit([row, other], [])
        with self.assertRaises(ValueError):
            audit([row], [second])

    def test_remove_events(self):
        ref = reference("ആപ്പ് [app] [beep] [ugh] [noise] <breath>")
        self.assertEqual(ref.split(), ["ആപ്പ്", "{app}"])

    def test_only_latin_word_openings(self):
        tokens = ["▁call", "call", "▁ഞാൻ", "▁", "▁3", "<|ml|>", "▁PHONE"]
        self.assertEqual(
            english_starts(tokens).tolist(),
            [True, False, False, False, False, False, True],
        )

    def test_learns_context_and_honors_frozen_odds(self):
        x = np.array([[-1.0], [1.0]] * 10)
        y = np.array([0.0, 1.0] * 10)
        w = fit(x, np.zeros(len(x)), y)
        self.assertGreater(w[0], 0)
        self.assertAlmostEqual(w[1], 0)
        self.assertLess(fit(x, x[:, 0] * 4, y)[0], w[0])
        with self.assertRaises(ValueError):
            fit(x, np.zeros(len(x)), y * 0)

    def test_decline_regressions(self):
        def entry(hits, wer=10, latin=0):
            return [{"hits": hits, "wer": wer}, {"latin": latin, "wer": 5}, {}]

        scores = {k: entry(5) for k in VARIANTS}
        scores.update(stock=entry(5))
        scores[VARIANTS[0]] = entry(9, wer=11)
        scores[VARIANTS[1]] = entry(8, latin=1)
        self.assertIsNone(choose(scores))
        scores[VARIANTS[2]] = entry(7)
        self.assertEqual(choose(scores), VARIANTS[2])

    def test_reject_changed_audio(self):
        with self.assertRaises(ValueError):
            evaluate([{"id": "one", "sha": "a"}], [{"id": "one", "sha": "b"}])

    def test_opt_in_is_language_specific(self):
        with patch.object(shruti_review, "ADAPTED", True):
            for lang in ("ta", "hi"):
                self.assertEqual(shruti_review.pack(lang), shruti_review.ROOT / lang)
            self.assertEqual(shruti_review.pack("ml").name, "ml-adapted")

    def test_incomplete_and_wrong_pack(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(shruti_review, "ROOT", Path(folder)),
            patch.object(shruti_review, "ADAPTED", False),
            patch.object(shruti_review, "load") as load,
        ):
            with self.assertRaises(FileNotFoundError):
                shruti_review.enable_adaptation()
            pack = Path(folder) / "ml-adapted"
            pack.mkdir()
            for name in shruti_review.FILES:
                (pack / name).touch()
            load.return_value.languages = ("ta", "en")
            with self.assertRaises(ValueError):
                shruti_review.enable_adaptation()
            self.assertFalse(shruti_review.ADAPTED)
            load.return_value.languages = ("ml", "en")
            shruti_review.enable_adaptation()
            self.assertTrue(shruti_review.ADAPTED)
