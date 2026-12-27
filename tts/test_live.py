"""No model downloads or GPU required."""

import json
import unittest

import numpy as np

from tts.live import contour, shape, target_seconds, trim, trim_lead
from tts.service import LocalVoice, unpack


def packet(samples, target="ml"):
    meta = json.dumps(
        {"text": "Hi", "translation": "ഹായ്", "target": target}, ensure_ascii=False
    )
    return meta.encode() + b"\n" + samples.astype("<f4").tobytes()


class VoiceTests(unittest.TestCase):
    def test_utterance_roundtrip(self):
        x = np.linspace(-0.01, 0.01, 16000)
        item, samples = unpack(packet(x))
        self.assertEqual(item["translation"], "ഹായ്")
        np.testing.assert_allclose(samples, x)

    def test_bad_input_does_not_launch_worker(self):
        service = LocalVoice("missing-python", False)
        for bad in [
            b"",
            b"[]\n",
            packet(np.ones(3)),
            packet(np.zeros(16000)),
            packet(np.full(16000, np.nan)),
            packet(np.ones(16000), "de"),
            packet(np.ones(160001)),
            packet(np.ones(4000)) + b"x",
        ]:
            self.assertEqual(service.request(bad), (400, b""))
        self.assertIsNone(service.process)
        self.assertEqual(service.request(packet(np.ones(16000))), (503, b""))
        service.close()
        self.assertEqual(service.request(), (503, b""))

    def test_trim_keeps_quiet_onsets_and_inner_pause(self):
        signal = np.r_[np.ones(2000), np.zeros(4000), np.ones(2000)] * 0.0001
        np.testing.assert_allclose(trim(np.pad(signal, 3200)), np.pad(signal, 960))
        padded = np.r_[np.zeros(4800), np.ones(24000) * 0.05]
        self.assertEqual(len(trim_lead(padded)), 24720)
        self.assertEqual(len(trim_lead(padded[4800:])), 24000)

    def test_tempo_bounds(self):
        for lang in ("en", "ml", "ta", "hi"):
            self.assertEqual(target_seconds(2, "hello", lang), 2)
            self.assertAlmostEqual(
                target_seconds(2, "x" * 100, lang), 3.3 if lang == "ml" else 3.2
            )
            self.assertEqual(target_seconds(9, "x" * 300, lang), 10)
        self.assertGreater(
            target_seconds(1.5, "வகுப்பு முடிந்ததும் நான் உனக்கு திரும்ப கால் செய்கிறேன்.", "ta"),
            2,
        )

    def test_frame_alignment(self):
        from tts.fast_decoder import frame_indices

        # Ordinary synthesis retains the backend's floor division and pad token.
        self.assertEqual(
            frame_indices(2, 3, 4, 7, False), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
        )
        # On a dense Malayalam target the voice reference cannot take up the
        # start of the translation. Its first and last tokens get time too.
        idx = frame_indices(3, 5, 12, 9, True)
        self.assertEqual(len(idx), 21)
        self.assertEqual(set(idx[:12]), set(range(3)))
        self.assertEqual(set(idx[12:]), set(range(3, 8)))
        self.assertEqual(idx, sorted(idx))

    def test_emphasis_is_bounded(self):
        x = np.repeat([0.05, 0.5], 8000)
        y = shape(x, np.ones(24000) * 0.2)
        self.assertTrue(np.isfinite(y).all())
        self.assertLessEqual(y.max(), 0.2 * 10 ** (0.2) + 1e-6)
        self.assertGreater(contour(y, 24000)[-5], contour(y, 24000)[5])
        self.assertEqual(y[0], 0)
        self.assertEqual(y[-1], 0)
