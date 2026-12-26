"""Synthetic-only stdin bridge for replaying local captions through DhVaani."""

import json
import sys
from time import perf_counter

import soundfile as sf
import torch
from cases import ROOT, panel
from engines import RATE, Cloner, audio

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    output = ROOT / "live"
    output.mkdir(exist_ok=True)
    model = Cloner("dh", "cuda")
    prompts = {key.split("-")[0]: path for key, path, _, _ in panel()}
    prompts["17"] = ROOT.parent / "live-mt/en-17.wav"
    warm = audio(prompts["2"])
    model.speak(warm, "ഞാൻ ലിങ്ക് അയച്ചിട്ടുണ്ട്.", "I sent the link.", 8, 2.5)
    print("READY", flush=True)
    for line in sys.stdin:
        item = json.loads(line)
        ident = str(item["id"])
        if ident not in prompts or not ident.isdigit():
            raise ValueError("Unknown fixture")
        started = perf_counter()
        ref = audio(prompts[ident])
        result = model.speak(ref, item["text"], item["translation"], 8, len(ref) / RATE)
        print(
            json.dumps(
                {
                    "tts": round(1000 * (perf_counter() - started)),
                    "duration": len(result) / RATE,
                }
            ),
            flush=True,
        )
        sf.write(output / (ident + ".wav"), result, RATE)
