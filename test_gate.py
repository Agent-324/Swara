"""Local tests for speech gating. Uses the installed Silero asset, not a microphone."""
import unittest

import numpy as np

from speech_gate import Gate, load_detector


class GateTests(unittest.TestCase):
    def test_stationary_noise(self):
        detector = load_detector()
        self.assertIsNotNone(detector)
        gate = Gate(detector)
        t = np.arange(16000 * 8) / 16000
        fan = np.random.default_rng(0).normal(0, 0.007, len(t)) + 0.01 * np.sin(2 * np.pi * 120 * t)
        for i, packet in enumerate(fan.astype('f').reshape(-1, 1280), 1):
            self.assertEqual(list(gate.feed(i, packet, i == 100)), [])

    def test_lookback_and_endpoint(self):
        gate = Gate(None)
        probabilities = iter([0, 0, 0, .5, .6, 0, 0, 0, 0, 0])
        gate.probability = lambda _: next(probabilities)
        packets = [event for i in range(1, 11)
                   for event in gate.feed(i, np.full(1280, 0.0001, dtype='f'))]
        self.assertEqual([i for i, _, _ in packets], list(range(2, 10)))
        self.assertEqual([i for i, _, final in packets if final], [9])
        self.assertEqual((gate.onset, gate.last), (2, 5))
        self.assertTrue(all(0.001 < audio.max() <= 1 for _, audio, _ in packets))

    def test_flush_during_speech(self):
        gate = Gate(None)
        gate.probability = lambda _: 1
        packets = list(gate.feed(1, np.ones(1280, dtype='f'), True))
        self.assertEqual(len(packets), 1)
        self.assertTrue(packets[0][2])
        self.assertEqual(gate.count, 0)


if __name__ == "__main__":
    unittest.main()
