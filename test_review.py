"""Tests for caption review and aggregated benchmark results."""
import unittest

from benchmark import score, summary
from live_asr import prefer_english


class ReviewTests(unittest.TestCase):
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
