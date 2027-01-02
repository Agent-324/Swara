"""CPU scoring of check_interpret captures. Synthetic-script errors include TTS errors."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from interpret import playback_breakdown

folder = Path(__file__).resolve().parents[1] / ".asr-panel/interpret"


def tokens(text):
    from score import normal

    return [t for word in text.split() if (t := normal(word))]


def error(reference, hyp, fn):
    from score import distance

    return round(100 * distance(fn(reference), fn(hyp)) / len(fn(reference)), 2)


def cue_estimate(lines, audio):
    """Run the real packet builder twice with a CPU timing probe instead of the GPU."""
    import io
    import wave

    from turn_audio import render_turn

    from tts.live import prompt_timing, trim
    from tts.service import unpack

    def estimate(trial):
        requests = []

        def measure(_model, packet, **options):
            data, ref = unpack(packet)
            requests.append(prompt_timing(data, len(trim(ref)) / 16000, **options))
            # The multi-part renderer validates WAV headers before joining.
            out = io.BytesIO()
            with wave.open(out, "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", ""))
                wav.writeframes(b"")
            return out.getvalue()

        for row in lines:
            start = (row["onset"] - 1) * 1280
            end = row["last"] * 1280
            if (
                row["target"] != "ml"
                or not 0 <= start < len(audio)
                or not start < end <= min(start + 480000, len(audio) + 12 * 1280)
            ):
                raise ValueError("Invalid Malayalam replay span")
            # The fixture ends before the silence packets used to close the gate.
            ref = np.pad(audio[start:end], (0, max(0, end - len(audio))))
            turn = {k: row[k] for k in ("text", "translation", "target")}
            render_turn(None, turn, ref, measure, True, exclude_ml_cue=trial)
        return requests

    control, trial = estimate(False), estimate(True)
    if [p for p, _ in control] != [p for p, _ in trial]:
        raise ValueError("Different prompts in the two arms")
    return sum(s for _, s in control), sum(s for _, s in trial)


def summary(path, features):
    from score import normal

    data = json.loads(path.read_text(encoding="utf8"))
    lines = data["lines"]
    lang = path.name.split("-")[0]
    source = 0 if lang == "en" else 1
    ref, target = [" ".join(p[i] for p in data["refs"]) for i in [source, 1 - source]]
    transcript = " ".join(p["text"] for p in lines)
    translation = " ".join(p["translation"] for p in lines)
    timing = playback_breakdown(lines, data["duration"])
    print("Playback at 1x (s)", {k: round(v, 2) for k, v in timing.items()})
    finish = timing["finish"]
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
    raw = folder / f"{path.stem}.input.wav"
    if "--cue-estimate" in sys.argv and lang == "en":
        audio, rate = sf.read(raw, dtype="float32")
        if audio.ndim != 1 or rate != 16000:
            raise ValueError("Expected a 16 kHz mono source")
        control, trial = cue_estimate(lines, audio)
        print(
            "Requested synthesis seconds, baseline / trial / difference",
            np.round([control, trial, control - trial], 3),
        )
    if not features:
        return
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
    from score import extractor

    features = extractor() if "--voice" in sys.argv else None
    pattern = "*-*-pilot.json" if "--pilot" in sys.argv else "*-*.json"
    for item in sorted(folder.glob(pattern)):
        if "--en" in sys.argv and not item.name.startswith("en-"):
            continue
        if "--ml" in sys.argv and not item.name.startswith("ml-"):
            continue
        summary(item, features)
