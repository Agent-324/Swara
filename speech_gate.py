"""Streaming speech detection using faster-whisper's bundled Silero v6 graph."""
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort


def load_detector():
    paths = Path(__file__).parent.glob(".venv/**/faster_whisper/assets/silero_vad_v6.onnx")
    path = next(paths, None)
    if not path:
        return None
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Gate:
    """One recurrent state per socket. Packet indices refer to original input time."""
    def __init__(self, detector, *, live_call=False, whole_turn=False):
        self.detector = detector
        self.live_call = live_call
        self.whole_turn = whole_turn
        self.continuous = False
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = self.h.copy()
        self.pending = np.zeros(64, dtype=np.float32)
        self.lead = deque(maxlen=8)
        self.onset = self.last = self.count = 0
        self.gain = 1.0
        self.strong = 0

    def probability(self, samples):
        # Each 32 ms analysis window needs the preceding 64 samples.
        data = np.concatenate((self.pending, samples))
        windows = np.lib.stride_tricks.sliding_window_view(data, 576)[::512]
        self.pending = data[len(windows) * 512:].copy()
        output, self.h, self.c = self.detector.run(
            None, {"input": np.ascontiguousarray(windows), "h": self.h, "c": self.c})
        return float(output.max())

    def feed(self, sequence, samples, flush=False):
        peak = float(np.max(np.abs(samples)))
        # Cap gain, back off immediately for loud sounds and avoid clipping.
        gain = min(128.0, 0.15 / max(peak, 1e-5))
        self.gain = min(gain, self.gain * 1.4) if self.count else gain
        level = float(samples @ samples) / len(samples)
        samples = samples * max(1.0, self.gain)
        probability = self.probability(samples)
        speech = probability >= (0.08 if self.count else 0.18)
        if speech:
            self.strong = self.last = sequence
        elif (self.count and sequence - self.strong <= 4
              and probability >= 0.03 and 1e-7 <= level < 1e-4):
            # Only bridge soft tails (-70 to -40 dBFS) within a confirmed turn.
            # A weak tail cannot keep a caption open indefinitely.
            self.last = sequence
        if not self.count:
            if not speech:
                self.lead.append((sequence, samples, probability))
                return
            while len(self.lead) > 2 and self.lead[1][2] < 0.06:
                self.lead.popleft()
            self.onset = max(1, sequence - len(self.lead))
            while self.lead:
                index, audio, _ = self.lead.popleft()
                self.count += 1
                yield index, audio, False
        self.count += 1
        final = flush or sequence - self.last >= 4 or self.count >= 375
        if self.whole_turn:
            # The Modal worker can translate one 30 s turn. Quiet vowels and
            # short breaths aren't endpoints. Preserve the short-answer path.
            gap = 6 if self.last - self.onset >= 35 else 4
            final = flush or sequence - self.last >= gap or (self.count >= 375 and not self.continuous)
        elif self.live_call:
            # 80 ms frames. Seek a short pause after 3.2 s, then a low-energy
            # boundary after 5 s. A hard cap keeps the reference below 10 s.
            pause = self.count >= 40 and sequence - self.last >= 2
            valley = self.count >= 63 and (not speech or level < 0.000001)
            final = final or pause or valley or self.count >= 96
        yield sequence, samples, final
        if final:
            self.count = 0
