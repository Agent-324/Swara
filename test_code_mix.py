"""Regression tests for script switching, English spellings and alignment."""
import unittest

from code_mix import english_forms, opening_name, repair_script, written_languages


class CodeMixTests(unittest.TestCase):
    def test_labels_follow_the_text(self):
        self.assertEqual(written_languages("நாளை meeting, சரி?"), ["ta", "en"])
        self.assertEqual(written_languages("Call എപ്പോൾ? 5 മണി"), ["en", "ml"])
        self.assertEqual(written_languages("നാളെ 2 बजे call"), ["ml", "hi", "en"])
        self.assertEqual(written_languages("... 42"), [])

    def test_borrowed_words_in_context(self):
        for raw, expected in [
            ("நாளை மீட்டிங், லிங்க் அனுப்பு", "நாளை meeting, link அனுப்பு"),
            ("നാളെ മീറ്റിംഗ്, ലിങ്ക് അയക്കൂ.", "നാളെ meeting, link അയക്കൂ."),
            ("ഇത് ഒരു പോസിറ്റീവ് ഇമ്പാക്ട് ആയിരുന്നു.", "ഇത് ഒരു positive impact ആയിരുന്നു."),
            ("நாளை online class இருக்கா?", "நாளை online class இருக்கா?"),
            ("லிங்க்", "லிங்க்"), ("മ്യൂട്ട്", "മ്യൂട്ട്"),
            ("ലിങ്കുകൾ കിട്ടിയോ", "ലിങ്കുകൾ കിട്ടിയോ"),
            ("ഇത് Aലിങ്ക് അല്ല", "ഇത് Aലിങ്ക് അല്ല"),
            ("ഇത് 2ലിങ്ക് അല്ല", "ഇത് 2ലിങ്ക് അല്ല"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(english_forms(raw), expected)
                self.assertEqual(english_forms(expected), expected)

    def test_native_name_requires_same_sounds(self):
        text = "राधा நீங்கள் பேசுங்க mute வேண்டாம்"
        self.assertEqual(repair_script(text, ("ta", "ராதா நீங்க பேசுங்க")),
                         "ராதா நீங்கள் பேசுங்க mute வேண்டாம்")
        self.assertEqual(repair_script(text, ("ta", "லதா நீங்க பேசுங்க")), text)
        self.assertEqual(repair_script(text, None), text)

    def test_early_hint_can_settle_a_draft_but_never_force_a_final(self):
        hint = ("ta", "ராதா நீங்க")
        self.assertEqual(opening_name("राधा", hint, draft=True), "ராதா")
        self.assertEqual(opening_name("राधा", hint), "राधा")
        self.assertEqual(opening_name("राधा से पूछो", hint, draft=True), "राधा से पूछो")
        self.assertEqual(opening_name("राधा നിങ്ങള് പറയൂ", hint), "राधा നിങ്ങള് പറയൂ")

    def test_full_reading_needs_anchors_and_preserves_order(self):
        hint = ("ml", "നാളെ മീറ്റിംഗ് കഴിഞ്ഞ് ലിങ്ക് അയക്കൂ")
        text = "tomorrow meeting कल link है"
        self.assertEqual(repair_script(text, hint), "tomorrow meeting കഴിഞ്ഞ് link അയക്കൂ")
        for original in ("tomorrow meeting कल link 2 है", "tomorrow call कल link है",
                         "tomorrow meeting कल है", "tomorrow meeting कल link file है",
                         "tomorrow meeting இன்று link है"):
            self.assertEqual(repair_script(original, hint), original)
        ambiguous = ("ml", "നാളെ മീറ്റിംഗ് ലിങ്ക് കഴിഞ്ഞ് ലിങ്ക് അയക്കൂ")
        self.assertEqual(repair_script(text, ambiguous), text)
