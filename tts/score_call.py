"""Score synthetic WebRTC captures against the reference received by DhVaani."""

import json
import sys

import numpy as np
import soundfile as sf
from cases import ROOT
from score import corr, distance, extractor, normal


def run(folder):
    items = json.loads((folder / "timing.json").read_text(encoding="utf8"))
    suffix = ".old.wav" if "--baseline" in sys.argv else ".wav"
    if "--baseline" in sys.argv:
        for row in items:
            stem = str(row["id"])
            old = folder / (stem + suffix)
            if (
                not old.exists()
                or old.stat().st_mtime_ns < (folder / "timing.json").stat().st_mtime_ns
            ):
                raise ValueError(
                    f"Regenerate {old.name} from this run before comparing"
                )
    if "--listen" in sys.argv:
        import os
        from pathlib import Path

        for folder_bin in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
            os.environ["PATH"] = str(folder_bin) + os.pathsep + os.environ["PATH"]
        from faster_whisper import WhisperModel
        from scipy.signal import resample_poly

        model = WhisperModel(
            str(ROOT.parents[1] / "turbo"),
            device="cuda",
            compute_type="float16",
            local_files_only=True,
        )
        errors = total = 0
        languages = {}
        for row in items:
            x, sr = sf.read(folder / (str(row["id"]) + suffix), dtype="float32")
            parts, _ = model.transcribe(
                resample_poly(x, 16000, sr),
                language=row["target"],
                beam_size=3,
                temperature=0.0,
                condition_on_previous_text=False,
            )
            heard = " ".join(s.text for s in parts).strip()
            goal = normal(row["translation"])
            print(row["id"], heard, flush=True)
            error = distance(normal(heard), goal)
            counts = languages.setdefault(row["target"], [0, 0])
            counts[0] += error
            counts[1] += len(goal)
            errors += error
            total += len(goal)
        print("Edits and reference characters by target", languages)
        print("Round-trip CER", errors, total, round(errors / total, 3))
        return
    features = extractor()
    values = []
    for row in items:
        ident = str(row["id"])
        reference = folder / (ident + ".ref.wav")
        sf.write(
            reference,
            np.fromfile(folder / (ident + ".f32"), "<f4"),
            16000,
            subtype="FLOAT",
        )
        before, f, e = features(reference)
        after, g, h = features(folder / (ident + suffix))
        metrics = [
            float(before @ after),
            abs(np.median(f) - np.median(g)),
            corr(f, g),
            corr(e, h),
        ]
        print(ident, np.round(metrics, 3))
        values.append(metrics)
    print(
        "Mean voice cosine, pitch error (st), pitch r, energy r",
        np.round(np.mean(values, axis=0), 3),
    )
    if "--baseline" in sys.argv:
        return
    print(
        "Rendered below 1 s", sum(r["rendered"] < 1000 for r in items), "of", len(items)
    )
    for name in ("mt", "ms", "tail", "rendered"):
        print(name, np.median([r[name] for r in items]))


if __name__ == "__main__":
    run(ROOT / ("call-extra" if "--extra" in sys.argv else "call"))
