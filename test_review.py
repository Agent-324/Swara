"""Tests for caption review and aggregated benchmark results."""
import unittest

from benchmark import score, summary
import numpy as np
from live_asr import prefer_english, quiet_tail


class ReviewTests(unittest.TestCase):
    def test_quiet_tail_needs_a_speech_peak_and_a_full_fade(self):
        frame = np.full(1280, 0.2, dtype=np.float32)
        frame[-239:] = 0
        self.assertFalse(quiet_tail(frame, 0.2))
        frame[-240] = 0
        self.assertTrue(quiet_tail(frame, 0.2))
        self.assertFalse(quiet_tail(frame, 0.0001))

    def test_english_review_cannot_erase_mixed_sentences(self):
        review = dict(text="The meeting is tomorrow.", probability=.99)
        for caption in ("meeting നാളെ നടക്കും", "meeting நாளை நடக்கும்", "meeting कल है"):
            with self.subTest(caption=caption):
                self.assertFalse(prefer_english(caption, review, None))
                self.assertTrue(prefer_english(caption, review, None, automatic=False))

    def test_plural_agreement_needs_an_exact_anchor(self):
        review = dict(text="Current hobby is only sleeping.", probability=.92)
        self.assertTrue(prefer_english("current hobbies होली sleepy", review, None))
        self.assertFalse(prefer_english("hobbies होली sleepy", review, None))
        self.assertFalse(prefer_english("current hobbies होली sleepy", review, ("ta", "ஒரு")))

    def test_agreement(self):
        review = dict(text="How are you today?", probability=.99)
        self.assertTrue(prefer_english("How are you टुडे", review, None))
        self.assertFalse(prefer_english("How are you टुडे", review, ("ml", "സുഖമാണോ")))
        self.assertFalse(prefer_english("GPay number പറയാമോ", review, None))
        self.assertFalse(prefer_english("How are you 2", review, None))
        self.assertFalse(prefer_english("How are you", {}, None))

    def test_deletions_and_latency(self):
        first = dict(text="", phrases=[])
        second = dict(text="I'll call.", phrases=[dict(first_ms=770, tail_ms=455)])
        score("One two three", first)
        score("I'll call", second)
        stats = summary([first, second])
        self.assertEqual(stats["empty"], 1)
        self.assertEqual(stats["wer"], .6)
        self.assertEqual(stats["p50_first_ms"], 770)


if __name__ == "__main__":
    unittest.main()
