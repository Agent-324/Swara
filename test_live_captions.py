import asyncio
import json
import unittest
from unittest.mock import patch

import gemini_live
from mixed_transcript import MixedTranscript


class MixedTests(unittest.TestCase):
    def test_lost_sentence_with_repeated_switch(self):
        m = MixedTranscript("ta")
        for draft in ["Are you coming?", "Are you coming? நான்", "Are you coming நான் இங்கே"]:
            m.observe(draft)
        self.assertEqual(m.finish("நான் இங்கே இருக்கிறேன்."),
                         "Are you coming? நான் இங்கே இருக்கிறேன்.")
        self.assertEqual(m.finish("நான் இங்கே இருக்கிறேன்."), "நான் இங்கே இருக்கிறேன்.")

    def test_rejected_revision_and_repeat(self):
        m = MixedTranscript()
        for _ in range(3):
            m.observe("Cancel this request. मैं जा रहा हूँ")
        self.assertEqual(m.finish("हम कल आएंगे"), "हम कल आएंगे")
        m.finish("Cancel this request.")
        for _ in range(3):
            m.observe("Cancel this request. मैं जा रहा हूँ")
        self.assertEqual(m.finish("मैं जा रहा हूँ"), "मैं जा रहा हूँ")

    @patch("mixed_transcript.COMMON", {"lunch"})
    def test_full_transliteration_needs_agreement(self):
        m = MixedTranscript("ta")
        m.observe("நாம லஞ்ச்")
        m.observe("நாம லஞ்ச் முடிச்சிட்டு")
        m.observe("நாம லஞ்ச் முடிச்சிட்டு பேசலாம்.")
        self.assertEqual(m.finish("Nama lunch mudichitu pesalam."),
                         "நாம lunch முடிச்சிட்டு பேசலாம்.")
        m.observe("நாம லஞ்ச் பேசலாம்")
        self.assertEqual(m.finish("Nama lunch pesalam."), "Nama lunch pesalam.")

    @patch("mixed_transcript.COMMON", {"lunch", "meeting"})
    def test_same_position_and_matching_sounds_only(self):
        for language, draft, final, expected in [
            ("ta", "நாம lunch பேசலாம்", "Nama lunch pesalam.", "நாம lunch பேசலாம்."),
            ("ta", "நாம lunch பேசலாம்", "Nama lunch elsewhere.", "நாம lunch elsewhere."),
            ("ml", "നാളെ meeting", "நாம lunch", "நாம lunch"),
            ("hi", "कल meeting है", "कल मीटिंग है", "कल meeting है"),
            ("en", "நாம lunch பேசலாம்", "Nama lunch pesalam.", "Nama lunch pesalam."),
            ("ta", "நாம lunch பேசலாம்", "Another message entirely.", "Another message entirely."),
        ]:
            with self.subTest(draft=draft, final=final, language=language):
                m = MixedTranscript(language)
                m.observe(draft)
                m.observe(draft)
                self.assertEqual(m.finish(final), expected)


class Socket:
    def __init__(self, *items):
        self.items = items
        self.sent = []

    async def __aiter__(self):
        for item in self.items:
            yield item

    async def send(self, data):
        self.sent.append(json.loads(data))


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_keeps_raw_and_normalized_mixed_caption(self):
        text = "നാളെ മീറ്റിംഗ് ഉണ്ട്."
        message = json.dumps({"serverContent": {"inputTranscription": {"text": text}}})
        browser = Socket()
        await gemini_live.download(browser, Socket(message), asyncio.Event(), "india")
        self.assertEqual(browser.sent[0]["text"], text)
        self.assertEqual(browser.sent[0]["recovered"], "നാളെ meeting ഉണ്ട്.")

    async def test_packets_and_drain(self):
        finished = asyncio.Event()
        finished.set()
        remote = Socket()
        browser = Socket(bytes(512), bytes(1280), "drain")
        self.assertTrue(await gemini_live.upload(browser, remote, finished))
        self.assertFalse(finished.is_set())
        self.assertEqual(len(remote.sent), 3)
        self.assertTrue(remote.sent[-1]["realtimeInput"]["audioStreamEnd"])

    async def test_original_final_preserved(self):
        def message(final, text):
            key = "inputTranscription" if final else "interimInputTranscription"
            return json.dumps({"serverContent": {key: {"text": text}}})
        draft = message(False, "How are you? நான் இங்கே")
        remote = Socket(draft, draft, draft, message(True, "நான் இங்கே"))
        browser = Socket()
        finished = asyncio.Event()
        await gemini_live.download(browser, remote, finished, "ta")
        self.assertTrue(finished.is_set())
        self.assertEqual(browser.sent[-1]["text"], "நான் இங்கே")
        self.assertEqual(browser.sent[-1]["recovered"], "How are you? நான் இங்கே")
