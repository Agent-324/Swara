import unittest

from tts.live import prompt_timing


class TimingTests(unittest.TestCase):
    def compare(self, text, duration=3.5, target="ml", source="hello"):
        row = {"text": source, "target": target, "translation": "... " + text}
        prompt, original = prompt_timing(row, duration, True)
        new_prompt, new = prompt_timing(row, duration, True, adaptive_ml=True)
        self.assertEqual(new_prompt, prompt)
        self.assertLessEqual(new, original)
        self.assertGreaterEqual(new, max(duration, 0.94 * original))
        return original, new

    def test_dense_sentence(self):
        text = "ഞങ്ങൾ ഇന്ന് രാവിലെ നേരത്തെ വീട്ടിൽ നിന്ന് ഇറങ്ങി."
        old, new = self.compare(text)
        self.assertLess(new, old)
        old, new = self.compare(text, source="Um, I should explain")
        self.assertEqual(old, new)
        for duration in (0.8, 2.39, 3.49, 8.0):
            old, new = self.compare(text, duration)
            self.assertEqual(new, old)
        for suffix in ("...", "…", "!", "?", " DRAM", " 80", " ൧"):
            old, new = self.compare(text + suffix)
            self.assertEqual(new, old)

    def test_shortlist_rejects_any_measured_regression(self):
        from demo.voice_results import shortlist

        a = {
            "id": "case",
            "lang": "ml",
            "arm": "baseline",
            "seconds": 4.0,
            "edits": 1,
            "identity": 0.7,
            "pitch": 0.5,
            "energy": 0.4,
        }
        b = dict(a, arm="tuned", seconds=3.9)
        self.assertEqual(shortlist([a, b]), ["case"])
        self.assertEqual(shortlist([a]), [])
        for k, v in [
            ("edits", 2),
            ("energy", 0.3),
            ("pitch", 0.4),
            ("identity", 0.6),
            ("invalid", True),
            ("seconds", 4.0),
        ]:
            self.assertEqual(shortlist([a, {**b, k: v}]), [])

    def test_no_human_panel_on_cloud(self):
        from demo.voice_trial import prepare

        for panel in ["human", "pilot", "other"]:
            with self.assertRaises(ValueError):
                prepare(panel, cloud=True)

    def test_other_languages(self):
        for target in ("ta", "hi", "en"):
            old, new = self.compare("Testing a longer string. " * 7, target=target)
            self.assertEqual(old, new)
