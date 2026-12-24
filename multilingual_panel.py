"""Whole-recording, local-only alternatives for the audited accuracy panel."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from compare_streams import audio
from sravaani_live import SNAPSHOT, LocalSraVaani, verify_snapshot

PANEL = Path(".asr-panel/accuracy")


def recognizer(name):
    if name.startswith("sra"):
        verify_snapshot()
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.append(str(Path(".asr-panel/deps").resolve()))
        import torch

        torch.set_num_threads(2)
        model = LocalSraVaani(SNAPSHOT, int(name[3:])).model

        @torch.inference_mode()
        def decode(x):
            stream = model.new_stream()
            for frame in np.pad(x, (0, -len(x) % 1280)).reshape(-1, 1280):
                model.stream_audio(stream, frame)
            return model.finalize(stream) or ""

        return decode

    for folder in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
    from faster_whisper import WhisperModel

    folder = "turbo" if name == "turbo" else ".asr-panel/large-v3"
    model = WhisperModel(
        folder, device="cuda", compute_type="float16", local_files_only=True
    )

    def transcribe(x):
        _, _, scores = model.detect_language(x)
        code = next(c for c, _ in scores if c in ("hi", "ml", "ta", "en"))
        segments, _ = model.transcribe(
            x,
            language=code,
            temperature=0,
            beam_size=5,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments)

    return transcribe


def run(name):
    import hashlib

    decode = recognizer(name)
    decode(np.zeros(16000, dtype="f"))
    with (PANEL / (name + ".jsonl")).open("w") as f:
        for row in json.loads((PANEL / "panel.json").read_text()):
            x = audio(PANEL / (row["id"] + ".wav"))
            if (
                hashlib.sha256((x * 32768).astype("<i2").tobytes()).hexdigest()
                != row["sha"]
            ):
                raise ValueError("Wrong audio")
            start = perf_counter()
            text = decode(x)
            ms = round((perf_counter() - start) * 1000)
            print(
                json.dumps(
                    {"id": row["id"], "sha": row["sha"], "ms": ms, "text": text}
                ),
                file=f,
                flush=True,
            )


def report():
    from accuracy_panel import outputs
    from score_speakers import summarize
    from speed_panel import ACCURACY, rows

    if not ACCURACY:
        raise ValueError("Use report --accuracy")
    data = rows()
    for name in ("old", "new", "turbo", "large-v3", "sra6", "sra6-gated"):
        if not (PANEL / (name + ".jsonl")).exists():
            continue
        a = outputs(name)
        if len(a) != len(data):
            print(name, len(a), "incomplete")
            continue
        if any(a[r["id"]]["sha"] != r["sha"] for r in data):
            raise ValueError("Mismatched recordings")
        print(name)
        for lang in ("ml", "ta", "hi", "all"):
            group = [r for r in data if lang == "all" or r["lang"] == lang]
            print(
                lang,
                summarize(group, lambda r, predictions=a: predictions[r["id"]]["text"]),
            )
        if name in ("old", "new"):
            print(
                "multiple segments", sum(len(item["frames"]) > 1 for item in a.values())
            )
            times = [
                t for item in a.values() for _, t in item["events"] if t is not None
            ]
        else:
            times = [item["ms"] for item in a.values()]
        print("p50,p95", np.percentile(times, [50, 95]))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] in ("turbo", "large-v3", "sra1", "sra6"):
        run(sys.argv[1])
    else:
        raise ValueError("Unknown model")
