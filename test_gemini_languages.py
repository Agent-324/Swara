import unittest

from gemini_live import setup


class LiveLanguageTests(unittest.TestCase):
    def hints(self, mode):
        return setup(mode)["setup"]["inputAudioTranscription"]["languageCodes"]

    def test_bilingual(self):
        for language in ("ta", "hi", "ml"):
            with self.subTest(language=language):
                self.assertEqual(self.hints(language), [language + "-IN", "en-IN"])

    def test_four_languages(self):
        self.assertCountEqual(self.hints("india"), ["en-IN", "ta-IN", "hi-IN", "ml-IN"])

    def test_auto_and_english(self):
        self.assertEqual(self.hints("auto"), [])
        self.assertEqual(self.hints("en"), ["en-IN"])
