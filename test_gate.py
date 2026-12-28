"""Local tests for speech gating. Uses the installed Silero asset, not a microphone."""
import unittest

import numpy as np

from speech_gate import Gate, load_detector


class GateTests(unittest.TestCase):
    def test_call_keeps_all_frames_below_voice_limit(self):
        gate = Gate(None, live_call=True)
        gate.probability = lambda _: 1
        frame = np.full(1280, .05, dtype="f")
        events = [event for i in range(1, 221) for event in gate.feed(i, frame, i == 220)]
        self.assertEqual([i for i, _, _ in events], list(range(1, 221)))
        self.assertEqual([i for i, _, end in events if end], [96, 192, 220])

    def test_call_prefers_a_pause_before_the_limit(self):
        gate = Gate(None, live_call=True)
        probabilities = iter([.8] * 42 + [0] * 2 + [.8] * 3)
        gate.probability = lambda _: next(probabilities)
        frame = np.full(1280, .05, dtype="f")
        ends = [i for i in range(1, 48) for _, _, end in gate.feed(i, frame) if end]
        self.assertEqual(ends, [44])
        self.assertEqual((gate.onset, gate.last), (45, 47))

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

    def endpoints(self, probabilities, level):
        gate = Gate(None)
        values = iter(probabilities)
        gate.probability = lambda _: next(values)
        return [i for i in range(1, len(probabilities) + 1)
                for _, _, final in gate.feed(i, np.full(1280, level, dtype="f"))
                if final]

    def test_bridge_weak_syllables_without_splitting(self):
        speech = [.8] + [.04] * 4 + [.9] + [0] * 4
        self.assertEqual(self.endpoints(speech, .005), [10])

    def test_weak_signal_cannot_open_or_hold_indefinitely(self):
        self.assertEqual(self.endpoints([.05] * 16, .02), [])
        self.assertEqual(self.endpoints([.8] + [.05] * 16, .005), [9])

    def test_loud_low_confidence_background_does_not_extend_turn(self):
        self.assertEqual(self.endpoints([.8] + [.04] * 5, .05), [5])

    def test_silence_still_closes_after_four_packets(self):
        self.assertEqual(self.endpoints([.8] + [.05] * 5, 0), [5])

    def test_flush_during_speech(self):
        gate = Gate(None)
        gate.probability = lambda _: 1
        packets = list(gate.feed(1, np.ones(1280, dtype='f'), True))
        self.assertEqual(len(packets), 1)
        self.assertTrue(packets[0][2])
        self.assertEqual(gate.count, 0)


if __name__ == "__main__":
    unittest.main()
