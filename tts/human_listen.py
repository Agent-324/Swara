"""Offline same-utterance listening controls for the local IndicVoices panel."""

import argparse
import gc
import json
import re
import unicodedata

import numpy as np
import soundfile as sf
import torch
from cases import ROOT
from engines import RATE, Cloner, audio

STORE = ROOT.parent / "acoustic"
OUTPUT = ROOT / "listening-ml"


def choose(indices):
    data = json.loads((STORE / "second.json").read_text(encoding="utf8"))
    selected = []
    speakers = set()
    for i in indices:
        row = data[i]
        if row["split"] != "test" or row["lang"] != "ml" or row["speaker"] in speakers:
            raise ValueError("Use distinct held-out Malayalam speakers")
        speakers.add(row["speaker"])
        text = re.sub(r"\{[^{}]*\}", "", row["refs"][0])
        text = unicodedata.normalize("NFC", " ".join(text.split()))
        path = STORE / (row["id"] + ".wav")
        if not text or path.resolve().parent != STORE.resolve():
            raise ValueError("Invalid recording")
        selected.append((path, text))
    return selected


def matched(x):
    # Apply one constant gain per recording. Do not alter timing or pitch.
    if not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-5:
        raise ValueError("Missing speech")
    return x * min(0.055 / np.sqrt(np.mean(x * x)), 0.94 / np.max(np.abs(x)))


def render(indices):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    samples = choose(indices)
    OUTPUT.mkdir(exist_ok=True)
    manifest = OUTPUT / "index.json"
    manifest.unlink(missing_ok=True)
    rows = []
    for i, (path, text) in enumerate(samples):
        ident = f"human{i}-ml"
        rows.append([ident, text, text])
        x, sr = sf.read(path, dtype="float32")
        sf.write(OUTPUT / f"{ident}.ref.wav", matched(x), sr)
    for label, engine in [("dh", "dh"), ("dhee", "dhee")]:
        model = Cloner(engine, "cuda")
        for (ident, text, _), (path, _) in zip(rows, samples, strict=True):
            ref = audio(path)
            wave = model.speak(ref, text, text, 8, len(ref) / RATE)
            sf.write(OUTPUT / f"{ident}.{label}.wav", matched(wave), RATE)
            print(ident, label, round(len(wave) / RATE, 2), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    manifest.write_text(json.dumps(rows), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "indices", nargs="+", type=int, help="Local test row numbers from second.json"
    )
    render(parser.parse_args().indices)
