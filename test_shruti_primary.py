"""Selection rules for live Shruti finals. No model files required."""

import unittest

from shruti_primary import decision


class PrimaryTests(unittest.TestCase):
    def test_specialist_can_change_opening_or_restore_an_english_name(self):
        self.assertEqual(decision("இன்று வந்து போகலாம்", "நாளை doctor வருவார்", "ta"), "shruti")
        self.assertEqual(decision("പാരിസ് ലണ്ടൻ", "Paris London", "ml"), "shruti")

    def test_abstain_on_conflicting_evidence(self):
        self.assertEqual(decision("இன்று call", "ഇന്ന് call", "ta"), "conflict")
        self.assertEqual(decision("ഇന്ന് call", "இன்று call", "ta"), "conflict")
        self.assertEqual(decision("ഇന്ന് call", "നാളെ call", "ml", hint=("ta", "test")), "conflict")
        self.assertEqual(decision("இன்று ഇന്ന്", "ഇന്ന് call", "ml"), "conflict")

    def test_deadline_and_manual_edits(self):
        self.assertEqual(decision("good morning", None, None), "no-pair")
        self.assertEqual(decision("நாளை phone", None, "ta"), "unavailable")
        self.assertEqual(decision("good morning", "നാളെ phone", "ml", verified=True), "english")
        self.assertEqual(decision("നാളെ phone", "ഇന്ന് phone", "ml", corrections=True), "corrections")

    def test_numeric_changes_clipping_and_loops(self):
        self.assertEqual(decision("நாளை 20", "இன்று 30", "ta"), "numbers")
        self.assertEqual(decision("നാളെ രാവിലെ വിളിക്കാമോ", "ok", "ml"), "length")
        self.assertEqual(decision("നാളെ രാവിലെ വിളിക്കാമോ", "ok ok ok ok ok", "ml"), "repetition")
