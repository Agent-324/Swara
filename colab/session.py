"""Single-clip interface using Swara's local models, never a public service."""

import json
import subprocess
import time

import numpy as np
import torch

import gama_stream
import shruti_review
from translation import live

LANGS = ("en", "ml", "hi", "ta")


class Swara:
    def __init__(self, *, review=False, weight_bank=None):
        self.mt = None
        self.bank = None
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        print("Loading Gama and Shruti")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.asr = gama_stream.Gama(device)
        if not review:
            shruti_review.enable_adaptation(encoder=True)
        for code in LANGS[1:]:
            shruti_review.load(code)
        if not review:
            from tts.engines import Cloner
            from tts.fast_decoder import TextCondition
            from tts.sampler import VoiceSampler

            print("Loading DhVaani and Vocos")
            self.voice = Cloner("dh", device)
            net = self.voice.net
            net.forward_text_inference_gt_duration = TextCondition(net, False)
            net.solver.sample = VoiceSampler(net.solver, device)
            if weight_bank:
                self.bank = weight_bank(self)
        print("Loading Bodhan on loopback")
        live.SERVER = live.SERVER.with_suffix("").resolve()
        devices = subprocess.run(
            [str(live.SERVER), "--list-devices"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for gpu in (
            [True, False] if device == "cuda" and "CUDA0" in devices else [False]
        ):
            print("Starting Bodhan on", "GPU" if gpu else "CPU", flush=True)
            self.mt = live.LocalTranslation(startup_seconds=240, timeout=60)
            self.mt.start(gpu)
            for _ in range(370):
                if self.mt.state != "loading":
                    break
                time.sleep(1)
            if self.mt.state == "ready":
                code, reply = self.mt.translate(
                    {"text": "Hello, how are you?", "target": "ml"}
                )
                if code == 200 and any(
                    0xD00 <= ord(ch) <= 0xD7F for ch in reply["translation"]
                ):
                    print("Swara ready · English / Malayalam / Tamil / Hindi")
                    return
            self.close()
        raise RuntimeError("Bodhan did not pass the translation check.")

    @torch.inference_mode()
    def process(self, raw, source, target):
        if source not in LANGS or target not in LANGS or source == target:
            raise ValueError("Choose different supported languages.")
        if not 1 <= len(raw) <= 20_000_000:
            raise ValueError("Choose one short audio file below 20 MB.")
        audio = subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-t",
                "10.1",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=raw,
            capture_output=True,
            timeout=25,
            check=True,
        )
        samples = np.frombuffer(audio.stdout, dtype="<f4").copy()
        if (
            not 3200 <= len(samples) <= 160000
            or not np.isfinite(samples).all()
            or np.max(abs(samples)) < 1e-5
        ):
            raise ValueError("Use 0.2–10 seconds of audible speech.")
        from tts.live import synthesize

        samples /= max(1.0, float(np.max(abs(samples))))
        turn = self.caption(samples, source, target)
        data = json.dumps(turn, ensure_ascii=False).encode() + b"\n" + samples.tobytes()
        if self.bank:
            self.bank.activate("voice")
        return turn, synthesize(self.voice, data)

    def caption(self, samples, source, target):
        return self.translate(self.transcribe(samples, source), target)

    @torch.inference_mode()
    def transcribe(self, samples, source):
        # A completed turn has no provisional captions. Skip the duplicate
        # Gama pass when the same primary Shruti transcript is available.
        if source != "en":
            primary = shruti_review.recognize(samples, source)
            if primary and primary.strip():
                return primary
        if self.bank:
            self.bank.activate("asr")
        stream = gama_stream.Stream(self.asr, source, chunk=1)
        for start in range(0, len(samples), 1280):
            text = stream.live_frame(
                samples[start : start + 1280], final=start + 1280 >= len(samples)
            )
        if not text.strip():
            raise ValueError("No speech recognized. Check the input language.")
        return text

    def translate(self, text, target):
        turn = {"text": text, "target": target}
        status, result = self.mt.translate(turn)
        if status != 200:
            raise RuntimeError(result.get("error", "Translation failed"))
        turn["translation"] = result["translation"]
        return turn

    def close(self):
        if self.mt:
            self.mt.close()
