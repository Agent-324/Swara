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
    def __init__(self, *, review=False):
        self.mt = None
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        print("Loading Gama and Shruti")
        self.asr = gama_stream.Gama("cuda")
        if not review:
            shruti_review.enable_adaptation(encoder=True)
        for code in LANGS[1:]:
            shruti_review.load(code)
        if not review:
            from tts.engines import Cloner
            from tts.fast_decoder import TextCondition
            from tts.sampler import VoiceSampler

            print("Loading DhVaani and Vocos")
            self.voice = Cloner("dh", "cuda")
            net = self.voice.net
            net.forward_text_inference_gt_duration = TextCondition(net, False)
            net.solver.sample = VoiceSampler(net.solver, "cuda")
        print("Loading Bodhan on loopback")
        live.SERVER = live.SERVER.with_suffix("")
        self.mt = live.LocalTranslation()
        self.mt.start(True)
        for _ in range(145):
            if self.mt.state == "ready":
                print("Swara ready · English / Malayalam / Tamil / Hindi")
                return
            if self.mt.state != "loading":
                break
            time.sleep(1)
        self.close()
        raise RuntimeError(
            "Bodhan did not start. Check GPU memory and the llama.cpp libraries."
        )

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
        return turn, synthesize(self.voice, data)

    @torch.inference_mode()
    def caption(self, samples, source, target):
        stream = gama_stream.Stream(self.asr, source, chunk=1)
        for start in range(0, len(samples), 1280):
            text = stream.live_frame(
                samples[start : start + 1280], final=start + 1280 >= len(samples)
            )
        if source != "en":
            text = shruti_review.recognize(samples, source) or text
        if not text.strip():
            raise ValueError("No speech recognized. Check the input language.")
        turn = {"text": text, "target": target}
        status, result = self.mt.translate(turn)
        if status != 200:
            raise RuntimeError(result.get("error", "Translation failed"))
        turn["translation"] = result["translation"]
        return turn

    def close(self):
        if self.mt:
            self.mt.close()
