"""Regression checks for final word selection and streaming spellings."""

import unittest
from unittest.mock import patch

from word_selection import call_spellings, recover_english


class SelectionTests(unittest.TestCase):
    def test_loanword_not_shruti_opening(self):
        self.assertEqual(
            recover_english("இன்று கபோர்ட் இருக்கு", "இங்கே cupboard இருக்கு", "ta"),
            "இன்று cupboard இருக்கு",
        )
        self.assertEqual(
            recover_english("ഇന്ന് ടിക്കറ്റ് കിട്ടി", "ഇപ്പോൾ ticket കിട്ടി", "ml"), "ഇന്ന് ticket കിട്ടി"
        )

    def test_name_list_needs_independent_sound_matches(self):
        base = "ഇന്ത്യ പാകിസ്ഥാൻ അഫ്ഗാനിസ്താൻ ശ്രീലങ്ക ബംഗ്ലാദേശ്"
        other = "india pakistan afghanistan sri lanka bangladesh"
        self.assertEqual(
            recover_english(base, other, "ml"), "ഇന്ത്യ pakistan afghanistan sri lanka bangladesh"
        )
        self.assertEqual(
            recover_english(base, "different country names sri lanka joke", "ml"), base
        )

    def test_ambiguous_or_repeated_english_retained(self):
        for a, b in [
            ("ഇന്ന് call call ഉണ്ട്", "ഇന്ന് cool call ഉണ്ട്"),
            ("ഇന്ന് diamond jubilee ഉണ്ട്", "ഇന്ന് diamond july ഉണ്ട്"),
            ("ഇന്ന് video call ഉണ്ട്", "ഇന്ന് call video ഉണ്ട്"),
            ("ഇന്ന് കാർ പാർക്ക്", "നാളെ car car പാർക്ക്"),
            ("ഇന്ന് 6 കാർ", "ഇന്ന് 7 car"),
            ("ഇന്ന് കാറ്", "இன்று car"),
        ]:
            with self.subTest(text=a):
                self.assertEqual(recover_english(a, b, "ml"), a)

    @patch("word_selection.COMMON", {"friend", "front"})
    def test_repeated_draft_support_and_attached_suffix(self):
        old = "ഇവിടെ friend ഉണ്ട്"
        alt = "ഇവിടെ front ഉണ്ട്"
        self.assertEqual(recover_english(old, alt, "ml", ["front"]), old)
        self.assertEqual(recover_english(old, alt, "ml", ["ഇവിടെ front", "ഇവിടെ front ഉണ്ട്"]), alt)
        self.assertEqual(
            recover_english("வாசல் friend-இல் இருக்கு", "வாசல் front இருக்கு", "ta"), "வாசல் front-இல் இருக்கு"
        )

    def test_initial_spelling_is_already_stable_in_drafts(self):
        for src, expected in (("ഹലോ", "hello"), ("ஹலோ", "hello"), ("ഓക്കെ", "okay"), ("சார்", "sir")):
            self.assertEqual(call_spellings(src), expected)
            self.assertEqual(call_spellings(src + ", Zoom 4"), expected + ", Zoom 4")
            self.assertEqual(call_spellings(src + "-ഇൽ"), src + "-ഇൽ")
        self.assertEqual(call_spellings("സാർ സാർ 123.4"), "sir sir 123.4")
        self.assertEqual(call_spellings("ബസിൽ പോകാം"), "ബസിൽ പോകാം")
