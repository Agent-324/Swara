"""Synthetic regressions for switching and stable first words."""

import unittest

from stable_caption import refine


class StabilityTests(unittest.TestCase):
    def test_mixed_script_suffix_and_longer_particles(self):
        g = "ഇവിടെ bankകളിലേക്ക് വരൂ"
        s = "ഇവിടെ ബാങ്കുകളിലേക്ക് വരൂ"
        self.assertEqual(refine(g, s, "ml", ["ഇവിടെ bank", g]), g)
        g = "എന്റെ college അവിടെ"
        s = "എന്റെ കോളേജുള്ളത് അവിടെ"
        self.assertEqual(refine(g, s, "ml", ["എന്റെ college", g]), "എന്റെ college ഉള്ളത് അവിടെ")

    def test_plural_requires_three_drafts(self):
        g = "അവിടെ dresses എവിടെ"
        s = "അവിടെ dress എവിടെ"
        self.assertEqual(refine(g, s, "ml", ["അവിടെ dresses", g]), s)
        self.assertEqual(refine(g, s, "ml", ["അവിടെ dresses", "അവിടെ dresses എ", g]), g)

    def test_shared_next_word_alone_does_not_lock_opening(self):
        for g, s in (
            ("അപ്പോൾ അത് മതിയാകും", "അപ്പം അത് മതിയാകും"),
            ("നാളെ meeting ഉണ്ട്", "ഇന്ന് meeting ഉണ്ട്"),
            ("അപ്പോൾ വിളിക്കാം", "ആ അപ്പോൾ വിളിക്കാം"),
        ):
            self.assertEqual(refine(g, s, "ml", [g, g]), s)

    def test_restore_english_and_keep_malayalam_endings(self):
        g = "നമ്മുടെ team അവിടെ location ഒന്ന്"
        s = "നമ്മുടെ ടീമോ അവിടെ ലൊക്കേഷനൊന്ന് ഇട്ടാൽ"
        self.assertEqual(
            refine(g, s, "ml", [g + " ഇനി", g]), "നമ്മുടെ team-ഓ അവിടെ location ഒന്ന് ഇട്ടാൽ"
        )
        g = "അവിടെ bill ഉണ്ടോ"
        self.assertEqual(
            refine(g, "അവിടെ ബില്ലിൽ ഉണ്ടോ?", "ml", ["അവിടെ bill", g]), "അവിടെ bill-ഇൽ ഉണ്ടോ?"
        )

    def test_no_invention_or_duplicate_from_missing_or_ambiguous_evidence(self):
        g = "നമ്മുടെ team അവിടെ"
        for s in ("നമ്മുടെ ടീമോ ടീം അവിടെ", "നമ്മുടെ വീട്ടിൽ അവിടെ", "നമ്മുടെ team ടീം അവിടെ"):
            self.assertEqual(refine(g, s, "ml", ["നമ്മുടെ team", g]), s)
        s = "നമ്മുടെ ടീം അവിടെ"
        self.assertEqual(refine(g, s, "ml", ["നമ്മുടെ", g]), s)
        self.assertEqual(refine(g, s, "ml", []), s)
        self.assertEqual(refine(g, s, "ta", [g, g]), s)

    def test_stable_native_opening_keeps_rest_of_shruti(self):
        g = "அப்புறம் ஒரு வீடு"
        s = "அப்றம் ஒரு மரம் இருக்கிறது"
        self.assertEqual(refine(g, s, "ta", ["அப்புறம் ஒரு", g]), "அப்புறம் ஒரு மரம் இருக்கிறது")
        self.assertEqual(refine(g, s, "ta", ["நாளை ஒரு", g]), s)

    def test_intro_only_removed_before_confirmed_two_word_prefix(self):
        g = "பெரிய building இங்கே"
        self.assertEqual(
            refine(g, "இது பெரிய building இருக்கு", "ta", ["பெரிய building", g]),
            "பெரிய building இருக்கு",
        )
        self.assertEqual(refine(g, "இது பெரிய car இருக்கு", "ta", [g, g]), "இது பெரிய car இருக்கு")

    def test_protect_name_switch_number_and_polarity(self):
        for g, s in (
            ("ഇല്ല meeting", "ഉണ്ട് meeting"),
            ("രണ്ട് meeting", "2 meeting"),
            ("ഇത് meeting", "Zoom meeting"),
            ("हाँ meeting", "നാളെ meeting"),
            ("അതെ meeting", "അല്ല അതെ meeting"),
        ):
            self.assertEqual(refine(g, s, "ml", [g, g]), s)

    def test_only_one_possible_restoration_per_draft_token(self):
        g = "ഇത് ration card ആണ്"
        s = "ഇത് റേഷൻ കാട് ആണ്"
        self.assertEqual(refine(g, s, "ml", ["ഇത് ration", g]), "ഇത് ration കാട് ആണ്")
