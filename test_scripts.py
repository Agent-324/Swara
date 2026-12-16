"""Script correction guardrails. No model files or audio needed."""
import unittest
import torch
from gama_stream import causal_mask

from gama_stream import SCRIPTS, aligned_opening, keeps_english, recent_script, supported_opening


class ScriptTests(unittest.TestCase):
    def test_batch_matches_rolling_history(self):
        for steps in (0, 1, 19, 55, 56, 200):
            mask = causal_mask(10, "cpu", torch.float32)
            mask[:, :, :max(0, 56 - steps)] = -torch.inf
            for row in range(10):
                actual = torch.where(mask[0, row] == 0)[0].tolist()
                expected = list(range(max(56 - steps, row), 57 + row))
                self.assertEqual(actual, expected)

    def test_history_alone_cannot_override_a_language_change(self):
        hint = ("ml", "ശരി ഞാൻ നാളെ")
        candidate = "ശരി ഞാൻ നാളെ വിളിക്കാം"
        original = "शरीर नहीं"
        self.assertTrue(supported_opening("ml", hint, candidate, original))
        self.assertFalse(supported_opening("ml", None, candidate, original))
        self.assertFalse(supported_opening("ta", hint, candidate, original))
        self.assertFalse(supported_opening("ml", hint, "ഇല്ല ഞാൻ നാളെ", original))
        self.assertFalse(supported_opening("ml", hint, candidate, "मैं meeting में हूँ"))

    def test_localized_repair(self):
        repaired = aligned_opening("കनാ മिന പുസ്തകം meeting at 4",
                                   "അവൾ ഒരു പുസ്തകം", SCRIPTS["ml"])
        self.assertEqual(repaired, "അവൾ ഒരു പുസ്തകം meeting at 4")

    def test_preserve_switches_and_uncertain_boundaries(self):
        for text in ("हाँ ഒരു പുസ്തകം", "കनാ മिന GPay പുസ്തകം",
                     "കनാ മिന 45 പുസ്തകം", "കनാ മिന പുസ്തകം പുസ്തകം",
                     "കनാ മिന മറ്റൊന്ന്"):
            self.assertEqual(aligned_opening(text, "അവൾ ഒരു പുസ്തകം", SCRIPTS["ml"]), text)

    def test_hint_requires_dominant_script(self):
        self.assertEqual(recent_script("നാളെ കാണാം meeting"), "ml")
        self.assertIsNone(recent_script("hi there"))
        self.assertIsNone(recent_script("നാളെ കാണാം कल मिलते हैं"))

    def test_terms_keep_order_and_repetitions(self):
        self.assertTrue(keeps_english("Wi Fi 2", "Wi-Fi connection 2"))
        self.assertFalse(keeps_english("number 2", "2 number"))
        self.assertFalse(keeps_english("go go", "go"))


if __name__ == "__main__":
    unittest.main()
