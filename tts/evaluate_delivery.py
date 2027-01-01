"""Compare delivery on existing offline bilingual DhVaani renders, without a GPU."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from bilingual import OUT, span
from scipy.signal import resample_poly
from score import corr, distance, extractor, normal

from tts.live import deliver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-ml", action="store_true")
    check = parser.parse_args().check_ml
    if check:
        import shruti_review

        shruti_review.enable_adaptation(encoder=True)
    edits = defaultdict(int)
    characters = 0
    features = extractor()
    reports = defaultdict(list)
    trials = json.loads((OUT / "index.json").read_text(encoding="utf8"))
    for row in trials:
        name = row["id"]
        ref = OUT / f"{name}.ref.wav"
        speaker, pitch, energy = features(ref)
        x, sr = sf.read(ref, dtype="float32")
        raw, rate = sf.read(OUT / f"{name}.dh.wav", dtype="float32")
        assert sr == 16000 and rate == 24000
        for mode in ("standard", "expressive"):
            start = time.perf_counter()
            y = deliver(x, raw, target=row["lang"], expressive=mode == "expressive")
            elapsed = (time.perf_counter() - start) * 1000
            assert np.isfinite(y).all() and np.max(np.abs(y)) <= 1.00001
            output = OUT / f"{name}.{mode}.wav"
            row["spans"][mode] = span(y, rate)
            gain = min(0.95 / abs(y).max(), 0.08 / np.sqrt(np.mean(y**2)))
            sf.write(output, y * gain, rate)
            if check and row["lang"] == "ml":
                audio, sr_out = sf.read(output, dtype="float32")
                heard = shruti_review.recognize(
                    resample_poly(audio, 16000, sr_out), "ml"
                )
                if heard is None:
                    raise RuntimeError("Shruti unavailable")
                goal = normal(row["tgt"])
                if mode == "standard":
                    characters += len(goal)
                edits[mode] += distance(normal(heard), goal)
            identity, p, e = features(output)
            reports[(row["lang"], mode)].append(
                [
                    speaker @ identity,
                    corr(pitch, p),
                    corr(energy, e),
                    elapsed,
                    len(y) / rate,
                ]
            )
    page = Path(__file__).with_name("bilingual.html").read_text(encoding="utf8")
    (OUT / "performance.html").write_text(
        page.replace("/*DATA*/[]", json.dumps(trials).replace("<", "\\u003c")),
        encoding="utf8",
    )
    if check:
        print("Malayalam character edits", dict(edits), "of", characters)
    for key, rows in reports.items():
        a = np.asarray(rows)
        print(
            key,
            len(rows),
            "mean speaker cosine, pitch and energy r",
            a[:, :3].mean(0).round(3),
            "median postprocessing ms",
            round(np.median(a[:, 3]), 2),
            "mean duration s",
            round(a[:, 4].mean(), 3),
        )


if __name__ == "__main__":
    main()
