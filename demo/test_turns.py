"""Offline regressions for whole-turn detection, captioning and voice limits."""

import io
import unittest
import wave

import numpy as np
import voice_codec
from modal_call import Gate
from turn_audio import memory_caption, memory_terms, pronounce, render_turn

from tts.service import unpack


class TurnTests(unittest.TestCase):
    @unittest.skipUnless(voice_codec.soundfile, "FLAC codec is optional")
    def test_lossless_and_limits(self):
        pcm = np.arange(-32768, 32768, dtype="<i2").tobytes()
        compressed = voice_codec.compress(pcm, 16000)
        self.assertEqual(voice_codec.decompress(compressed, 16000, 30), pcm)
        for rate, limit in ((24000, 30), (16000, 1)):
            with self.assertRaises(ValueError):
                voice_codec.decompress(compressed, rate, limit)
        sound = voice_codec.decode_voice(voice_codec.compress(pcm, 24000))
        with wave.open(io.BytesIO(sound)) as stream:
            self.assertEqual(stream.readframes(stream.getnframes()), pcm)
        self.assertEqual(
            voice_codec.decode_voice(voice_codec.encode_voice(sound)), sound
        )

    def ends(self, probabilities):
        it = iter(probabilities)
        gate = Gate(None, whole_turn=True)
        gate.probability = lambda _: next(it)
        x = np.zeros(1280, dtype="f")
        return [
            seq
            for i in range(1, len(probabilities) + 1)
            for seq, _, final in gate.feed(i, x)
            if final
        ]

    def test_breath_and_quiet_frames(self):
        self.assertEqual(
            self.ends(
                [0.8] * 42 + [0] * 2 + [0.8] * 55 + [0] * 5 + [0.8] * 50 + [0] * 6
            ),
            [160],
        )
        self.assertEqual(self.ends([0.8] * 12 + [0] * 4), [16])
        self.assertEqual(self.ends([0.8] * 750), [375, 750])

    def test_technical_context(self):
        self.assertEqual(memory_terms("Computer uses dram"), "Computer uses DRAM")
        self.assertEqual(memory_terms("GPU needs more VRM"), "GPU needs more VRAM")
        self.assertEqual(memory_terms("8 GB of Viram"), "8 GB of VRAM")
        for s in (
            "I called Viram",
            "GPU VRM cooling",
            "A dram of whisky",
            "VRM voltage requirements",
        ):
            self.assertEqual(memory_terms(s), s)
        label = memory_caption("DRAM and VRAM", "ഡി.ആർ.എ.എം. ഒപ്പം VRAM")
        self.assertEqual(label, "DRAM ഒപ്പം VRAM")
        self.assertEqual(pronounce("DRAM and VRAM", label), "ഡി റാം ഒപ്പം വി റാം")

    def test_complete_audio(self):
        for seconds in [3, 8, 8.08, 11.4, 17, 25, 30]:
            sent = []

            def synth(model, packet, expressive, sent=sent):
                part, ref = unpack(packet)
                self.assertTrue(expressive)
                sent.append((part, len(ref)))
                buf = io.BytesIO()
                with wave.open(buf, "wb") as w:
                    w.setparams((1, 2, 24000, 0, "NONE", ""))
                    w.writeframes(bytes([len(sent), 0]) * 2400)
                return buf.getvalue()

            x = np.ones(int(seconds * 16000), dtype="f") * 0.1
            turn = {
                "text": " ".join(f"source{i}" for i in range(45)),
                "translation": " ".join(f"word{i}" for i in range(42)),
                "target": "en",
            }
            wav = render_turn(None, turn, x, synth, True)
            self.assertEqual(sum(n for _, n in sent), len(x))
            for k in ("text", "translation"):
                self.assertEqual(" ".join(part[k] for part, _ in sent), turn[k])
            with wave.open(io.BytesIO(wav)) as w:
                audio = np.frombuffer(w.readframes(w.getnframes()), "<i2")
                np.testing.assert_array_equal(
                    audio[audio != 0], np.repeat(np.arange(1, len(sent) + 1), 2400)
                )
