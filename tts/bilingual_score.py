"""Offline intelligibility and delivery checks. Never used on a live call."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from bilingual import ENGINES, OUT
from scipy.signal import resample_poly
from score import corr, distance, extractor, normal


def measure(rows, asr):
    if asr:
        for folder in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
        from faster_whisper import WhisperModel

        from shruti_review import recognize

        model = WhisperModel(
            "turbo", device="cuda", compute_type="float16", local_files_only=True
        )
    else:
        profile = extractor()
    scores = defaultdict(list)
    for row in rows:
        lang = row["lang"]
        if not asr:
            speaker, pitch, energy = profile(OUT / (row["id"] + ".ref.wav"))
        for engine in ENGINES:
            for post in ("", "-guided"):
                key = engine + post
                path = OUT / (row["id"] + "." + key + ".wav")
                if asr:
                    wav, sr = sf.read(path, dtype="float32")
                    x = resample_poly(wav, 16000, sr)
                    segments, _ = model.transcribe(
                        x,
                        language=lang,
                        beam_size=3,
                        temperature=0.0,
                        condition_on_previous_text=False,
                    )
                    heard = " ".join(s.text for s in segments).strip()
                    goal = normal(row["tgt"])
                    result = [len(goal), distance(normal(heard), goal)]
                    if lang == "ml":
                        second = recognize(x, "ml")
                        if second is None:
                            raise ValueError("Check Shruti installation")
                        result.append(distance(normal(second), goal))
                    print(row["id"], key, result, heard[:64], flush=True)
                else:
                    v, p, e = profile(path)
                    result = [
                        speaker @ v,
                        corr(pitch, p),
                        corr(energy, e),
                        abs(row["spans"][key] - row["spans"]["ref"]),
                    ]
                scores[(lang, key)].append(result)
    for k, records in scores.items():
        a = np.asarray(records)
        print(k, len(a), a.sum(axis=0) if asr else a.mean(axis=0).round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr", action="store_true")
    measure(
        json.loads((OUT / "index.json").read_text(encoding="utf8")),
        parser.parse_args().asr,
    )
