import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent / "indic"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


class IndicRecognizer:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.encoder = ort.InferenceSession(str(ROOT / "encoder_int8.onnx"), options)
        self.decoder = ort.InferenceSession(str(ROOT / "ctc_decoder_int8.onnx"), options)
        self.filters = np.asarray(read("mel_filters"), dtype=np.float32)
        self.window = np.pad(np.asarray(read("hanning_window"), dtype=np.float32), 56)
        self.indices = read("language_indices")
        self.vocab = read("vocab")

    def acoustic_scores(self, audio):
        # NeMo frontend: pre-emphasis, centered STFT and per-channel normalization.
        signal = audio.copy()
        signal[1:] -= 0.97 * audio[:-1]
        frames = np.lib.stride_tricks.sliding_window_view(
            np.pad(signal, 256, mode="reflect"), 512
        )[::160]
        power = np.abs(np.fft.rfft(frames * self.window)) ** 2
        mel = np.log(power @ self.filters + 2 ** -24)
        mel = (mel - mel.mean(axis=0)) / (mel.std(axis=0) + 1e-5)
        features = mel.T[None].astype(np.float32)
        length = np.array([len(mel)], dtype=np.int64)
        if len(self.encoder.get_inputs()[1].shape) == 2:
            length = length[None]
        encoded = self.encoder.run(None, {"audio_signal": features, "length": length})[0]
        return self.decoder.run(None, {"encoder_output": encoded})[0][0]

    def opening_hint(self, audio):
        scores = self.acoustic_scores(audio)
        evidence = {}
        for code in ("hi", "ml", "ta"):
            active = self.indices[code]
            best = scores[:, active[1:-1]].max(axis=1)
            evidence[code] = np.clip(best - scores[:, active[-1]], -4, 4).mean()
        winner, runner, _ = sorted(evidence, key=evidence.get, reverse=True)
        if winner != "hi" and evidence[winner] - evidence[runner] >= 0.45:
            return winner, self.decode(scores, winner)
        return None

    def transcribe(self, audio, language, *, auto=False):
        scores = self.acoustic_scores(audio)
        if auto and language in ("ml", "ta") and len(audio) >= 24000:
            # Use acoustic evidence already computed for the transcript. Compare
            # nonblank token scores relative to the shared CTC blank. Clip extreme
            # frames so that isolated sounds cannot force a script change.
            evidence = {}
            for code in ("ml", "ta"):
                active = self.indices[code]
                best = scores[:, active[1:-1]].max(axis=1)
                evidence[code] = np.clip(best - scores[:, active[-1]], -4, 4).mean()
            alternative = "ml" if language == "ta" else "ta"
            if evidence[alternative] > evidence[language] + 0.35:
                language = alternative
        return self.decode(scores, language)

    def decode(self, scores, language):
        indices = self.indices[language]
        tokens = scores[:, indices].argmax(axis=1)
        distinct = tokens[np.r_[True, tokens[1:] != tokens[:-1]]]
        words = [self.vocab[language][i] for i in distinct if 0 < i < len(indices) - 1]
        return "".join(words).replace("▁", " ").strip()

