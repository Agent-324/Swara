"""CPU scoring of check_interpret captures. Synthetic-script errors include TTS errors."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from score import distance, extractor, normal

folder = Path(__file__).resolve().parents[1] / ".asr-panel/interpret"


def tokens(text):
    return [t for word in text.split() if (t := normal(word))]


def error(reference, hyp, fn):
    return round(100 * distance(fn(reference), fn(hyp)) / len(fn(reference)), 2)


def summary(path, features):
    data = json.loads(path.read_text(encoding="utf8"))
    lines = data["lines"]
    lang = path.name.split("-")[0]
    source = 0 if lang == "en" else 1
    ref, target = [" ".join(p[i] for p in data["refs"]) for i in [source, 1 - source]]
    transcript = " ".join(p["text"] for p in lines)
    translation = " ".join(p["translation"] for p in lines)
    finish = 0.0
    for line in lines:
        finish = max(line["received"], finish) + line["duration"]
    print(
        path.stem,
        len(lines),
        "sections, start, final receipt, estimated end, input",
        np.round(
            [
                lines[0]["audible"],
                lines[-1]["received"],
                finish,
                data["duration"],
            ],
            2,
        ),
    )
    print(
        "script WER, CER, target edit %",
        error(ref, transcript, tokens),
        error(ref, transcript, normal),
        error(target, translation, normal),
    )
    print(
        "receipt after boundary p50/p95",
        np.round(
            np.percentile([p["received"] - 0.08 * p["last"] for p in lines], [50, 95]),
            2,
        ),
    )
    if not features:
        return
    raw = folder / f"{path.stem}.input.wav"
    audio = [sf.read(folder / f"{path.stem}-{row['last']}.wav")[0] for row in lines]
    sf.write(folder / f"{path.stem}.output.wav", np.concatenate(audio), 24000)

    # Average over equal-duration windows in each recording to avoid
    # favoring either method's choice of section lengths.
    def profile(samples, rate, suffix):
        vec = []
        f0 = []
        for i, x in enumerate(
            np.array_split(samples, max(1, round(len(samples) / rate / 7)))
        ):
            tmp = folder / f"{path.stem}.{suffix}.{i}.wav"
            sf.write(tmp, x, rate)
            v, f, _ = features(tmp)
            vec.append(v)
            f0.extend(f)
            tmp.unlink()
        centroid = np.mean(vec, axis=0)
        return centroid / np.linalg.norm(centroid), np.median(f0)

    a, f = profile(*sf.read(raw), "in")
    b, g = profile(np.concatenate(audio), 24000, "out")
    print(
        "voice centroid cosine, absolute median pitch error (semitones)",
        np.round([a @ b, abs(f - g)], 3),
    )


if __name__ == "__main__":
    features = extractor() if "--voice" in sys.argv else None
    pattern = "*-*-pilot.json" if "--pilot" in sys.argv else "*-*.json"
    for item in sorted(folder.glob(pattern)):
        if "--en" in sys.argv and not item.name.startswith("en-"):
            continue
        if "--ml" in sys.argv and not item.name.startswith("ml-"):
            continue
        summary(item, features)
