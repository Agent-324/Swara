"""Check English outputs separately with the local Whisper environment."""

import argparse
import json
import os
import sys
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly


def english(folder, device):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tts"))
    from score import distance, normal

    cases = json.loads((folder / "cases.json").read_text(encoding="utf8"))
    if device == "cuda":
        for d in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
            os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]
    model = WhisperModel(
        str(Path("turbo").resolve()),
        device=device,
        compute_type="int8_float16" if device == "cuda" else "int8",
        cpu_threads=4,
        local_files_only=True,
    )
    stats = []
    transcripts = {}
    for arm in ("baseline", "tuned", "maya"):
        count = errors = total = 0
        for row in cases:
            if row["target"] != "en":
                continue
            file = folder / arm / (row["id"] + ".wav")
            if not file.exists():
                continue
            audio, rate = sf.read(file, dtype="float32")
            key = rate, audio.tobytes()
            if key not in transcripts:
                segments, _ = model.transcribe(
                    resample_poly(audio, 16000, rate),
                    language="en",
                    beam_size=3,
                    condition_on_previous_text=False,
                )
                transcripts[key] = normal(
                    " ".join(segment.text for segment in segments)
                )
            heard = transcripts[key]
            text = normal(row["translation"])
            edits = distance(text, heard)
            stats.append(
                {"arm": arm, "id": row["id"], "edits": edits, "chars": len(text)}
            )
            total += len(text)
            errors += edits
            count += 1
        if total:
            print(
                arm,
                count,
                "English clips",
                errors,
                "edits",
                total,
                "characters",
                round(100 * errors / total, 2),
                "CER %",
                flush=True,
            )
    (folder / f"english-{device}.json").write_text(json.dumps(stats), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    english(args.folder, args.device)
