import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

import numpy as np

from automatic_review import PauseReview
from routing import choose_pair, evidence, prefer_gama
from shruti_primary import decision
from shruti_review import ScoredText, recognize
from train_routing import fit


class RoutingTests(unittest.TestCase):
    def test_override_only_on_native_drafts(self):
        for draft in ("hello", "नमस्ते", "ഇത് தமிழ்"):
            self.assertEqual(
                choose_pair("auto", draft, None, (0.92, -0.1)), (None, False)
            )
        self.assertEqual(choose_pair("ml", "தமிழ்", None, (0.93, -0.1)), ("ml", False))
        self.assertEqual(
            choose_pair("auto", "ഇന്ന് call", None, (0.95, -0.1)), ("ta", True)
        )
        self.assertEqual(
            choose_pair("auto", "ഇന്ന് call", None, (0.02, -0.1)), ("ml", False)
        )

    def test_pending_or_failed_measurement(self):
        f = Future()
        self.assertIsNone(evidence(f))
        f.set_exception(RuntimeError())
        self.assertIsNone(evidence(f))

    def test_recheck_preview(self):
        pool = Mock()
        p = PauseReview(pool, "auto", anticipate=True)
        for _ in range(5):
            p.feed(np.ones(1280), False, False, "ഇന്ന്", None)
        p.feed(np.zeros(1280), False, False, "ഇന്ന്", None)
        first = p.job
        p.feed(np.zeros(1280), True, False, "ഇന്ന്", None, measurement=(0.91, -0.2))
        first.cancel.assert_called_once()
        self.assertTrue(p.strong)
        self.assertEqual(p.code, "ta")
        p.cancel()
        self.assertFalse(p.strong)

    def test_number_and_script_rules_still_apply(self):
        self.assertEqual(decision("ഇത് 3", "இன்று 4", "ta", strong=True), "numbers")
        self.assertNotEqual(decision("இது ഇന്ന്", "இன்று", "ta", strong=True), "shruti")
        self.assertEqual(decision("ഇത്", "இன்று", "ta", strong=True), "shruti")
        self.assertNotEqual(decision("ഇത്", "இன்று", "ta"), "shruti")

    def test_low_confidence_dropped_switch(self):
        g = "ഇന്ന് call ഉണ്ട്"
        self.assertTrue(
            prefer_gama(g, ScoredText("ഇന്ന് ഉണ്ട്", -0.25), [g, g], (0.6, -0.1))
        )
        self.assertFalse(
            prefer_gama(g, ScoredText("ഇന്ന് ഉണ്ട്", -0.04), [g, g], (0.6, -0.1))
        )
        self.assertFalse(prefer_gama(g, "ഇന്ന് ഉണ്ട്", [g, g], None))

    @patch("shruti_review.available", return_value=["ml"])
    @patch("shruti_review.load")
    def test_confidence_excludes_language_eos_and_special_tokens(self, load, _):
        class FakeModel:
            text, eos = 3, 1

            def step(self, values):
                return np.array([values], dtype=np.float32), {}

            def transcribe(self, *args, **kwargs):
                self.step([0, 0, 0, 10])
                self.step([3, 0, 0, 100])
                self.step([1, 3, 0, 20])
                return {"text": "ഇന്ന്"}

        load.return_value = FakeModel()
        result = recognize(np.ones(1280), "ml", scored=True)
        self.assertEqual(result, "ഇന്ന്")
        self.assertAlmostEqual(result.confidence, -np.log(1 + 2 * np.exp(-3)), places=5)

    def test_learned_score_order(self):
        x = np.array([[1, 2], [2, 2], [-1, 2], [-2, 2]], dtype=float)
        w, b = fit(x, np.array([1, 1, -1, -1]))
        self.assertTrue(np.all(np.sign(x @ w + b) == [1, 1, -1, -1]))
