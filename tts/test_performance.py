"""No model files, private clips, network or GPU required."""

import unittest

import numpy as np

from tts.performance import restore_spaces, spoken_text


def phrase(pause, width):
    voiced = np.full(width * 60, 0.1, dtype=np.float32)
    return np.concatenate((voiced, pause, voiced))


class PerformanceTests(unittest.TestCase):
    def test_fillers_require_evidence(self):
        self.assertEqual(spoken_text("Um, hello", "ഹലോ", "ml"), "ഉം, ഹലോ")
        self.assertEqual(
            spoken_text("Hello um there", "Hello, there", "en"), "Hello, um, there"
        )
        for text in (
            "a summer day",
            "the umbrella",
            "hello",
            "number 2",
            "hello um there",
        ):
            self.assertEqual(spoken_text(text, "नमस्ते", "hi"), "नमस्ते")
        self.assertEqual(spoken_text("um yes", "um, sure", "en"), "um, sure")
        self.assertEqual(spoken_text("uh yes", "x" * 512, "ta"), "x" * 512)

    def test_gaps_only_extend_at_quiet_slots(self):
        ref = phrase(np.zeros(160 * 18), 160)
        dst = phrase(np.zeros(240 * 6), 240)
        result = restore_spaces(ref, dst)
        self.assertEqual(len(result) - len(dst), 240 * 12)
        self.assertEqual(np.count_nonzero(result), np.count_nonzero(dst))
        for audio in [
            np.ones_like(dst),
            phrase(np.zeros(240 * 22), 240),
            np.zeros(200),
        ]:
            np.testing.assert_array_equal(restore_spaces(ref, audio), audio)
        long = phrase(np.zeros(160 * 80), 160)
        self.assertLessEqual(len(restore_spaces(long, dst)) - len(dst), 240 * 18)

    def test_weak_breath_envelope_without_source_replay(self):
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 0.005, 3200)
        air = noise * np.hanning(len(noise))
        dst = phrase(np.zeros(240 * 20), 240)
        output = restore_spaces(phrase(air, 160), dst)
        self.assertTrue(np.isfinite(output).all())
        gap = output[14400:-14400]
        self.assertGreater(gap.std(), 0.0001)
        self.assertLessEqual(np.max(np.abs(gap)), 0.025)
        sampled = np.interp(np.arange(3200) * 1.5, np.arange(len(gap)), gap)
        self.assertLess(abs(np.corrcoef(sampled, air)[0, 1]), 0.1)
        for rejected in [
            np.zeros(3200),
            noise,
            0.005 * np.sin(np.arange(3200) * 0.2) * np.hanning(3200),
        ]:
            np.testing.assert_array_equal(
                restore_spaces(phrase(rejected, 160), dst), dst
            )
