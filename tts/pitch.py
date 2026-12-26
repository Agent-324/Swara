"""Controlled, same-speaker pitch transfer. This does not label emotions."""

import argparse
import json

import numpy as np
import parselmouth as pm
import soundfile as sf
import torch
from cases import LANGS, LINES, ROOT
from engines import RATE, Cloner, audio
from parselmouth.praat import call


def vary(source, factor, path):
    manipulation = call(source, "To Manipulation", 0.01, 70, 400)
    tier = call(manipulation, "Extract pitch tier")
    call(tier, "Multiply frequencies", 0, source.duration, factor)
    call([tier, manipulation], "Replace pitch tier")
    shifted = call(manipulation, "Get resynthesis (overlap-add)")
    shifted.save(str(path), "WAV")


def pitch(path):
    f0 = (
        pm.Sound(str(path))
        .to_pitch(pitch_floor=70, pitch_ceiling=450)
        .selected_array["frequency"]
    )
    if (f0 > 0).sum() < 10:
        raise ValueError("Too little voiced speech")
    return float(12 * np.log2(np.median(f0[f0 > 0])))


def run(name, n, precision):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    output = ROOT / f"pitch-{name}-{n}-{precision}"
    output.mkdir(exist_ok=True)
    model = Cloner(name, "cuda")
    src = pm.Sound(str(ROOT / "refs/slow.wav"))
    measures = {}
    for variant, factor in (("lower", 0.85), ("higher", 1.18)):
        ref = output / (variant + ".wav")
        vary(src, factor, ref)
        x = audio(ref)
        values = {"ref": pitch(ref)}
        for lang, text in zip(LANGS, LINES[2], strict=True):
            with torch.autocast(
                "cuda", enabled=precision == "bf16", dtype=torch.bfloat16
            ):
                y = model.speak(x, LINES[2][0], text, n, len(x) / RATE)
            wav = output / f"{variant}-{lang}.wav"
            sf.write(wav, y, RATE)
            values[lang] = pitch(wav)
        measures[variant] = values
    delta = {
        k: round(v - measures["lower"][k], 2) for k, v in measures["higher"].items()
    }
    print(name, n, precision, delta, flush=True)
    (output / "delta.json").write_text(json.dumps(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["dh", "dhee", "f5"])
    p.add_argument("n", type=int)
    p.add_argument("--precision", default="tf32", choices=["tf32", "bf16"])
    run(**vars(p.parse_args()))
