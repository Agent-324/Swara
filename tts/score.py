"""Acoustic checks on saved clips. No labels for emotions are inferred."""

import argparse
import json
import unicodedata
from functools import lru_cache

import numpy as np
from cases import LANGS, ROOT, panel
from listen import jsonlines


def normal(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFC", text.casefold())
        if unicodedata.category(c)[0] in "LMN"
    )


def distance(a, b):
    last = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (x != y)))
        last = row
    return last[-1]


def profile(x):
    import parselmouth

    snd = parselmouth.Sound(x, sampling_frequency=16000)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=450).selected_array[
        "frequency"
    ]
    pitch = f0[f0 > 0]
    windows = x[: len(x) // 320 * 320].reshape(-1, 320)
    energy = 10 * np.log10(1e-9 + (windows**2).mean(axis=1))
    if len(pitch) < 10:
        raise ValueError("Too little voiced speech")
    return np.log2(pitch) * 12, energy


def corr(a, b):
    def scaled(x):
        return np.interp(np.linspace(0, len(x) - 1, 100), np.arange(len(x)), x)

    if min(np.std(a), np.std(b)) < 1e-6:
        return 0.0
    return float(np.corrcoef(scaled(a), scaled(b))[0, 1])


def extractor():
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    from scipy.signal import resample_poly

    torch.set_num_threads(1)
    ops = ort.SessionOptions()
    ops.intra_op_num_threads = 2
    model = ort.InferenceSession(
        str(ROOT / "spk/voxceleb_resnet34_LM.onnx"),
        sess_options=ops,
        providers=["CPUExecutionProvider"],
    )

    @lru_cache(maxsize=64)
    def features(path):
        x, sr = sf.read(path, dtype="float32")
        if sr != 16000:
            x = resample_poly(x, 16000, sr)
        frames = torchaudio.compliance.kaldi.fbank(
            torch.from_numpy(x)[None] * 32768,
            num_mel_bins=80,
            sample_frequency=16000,
            dither=0,
        )
        features = (frames - frames.mean(dim=0, keepdim=True)).numpy()[None]
        v = model.run(None, {"feats": features})[0][0]
        return v / np.linalg.norm(v), *profile(x)

    return features


def acoustic(folder, features):
    times = jsonlines(folder / "times.jsonl")
    with (folder / "acoustic.jsonl").open("w", encoding="utf8") as out:
        for ident, path, _, _ in panel():
            if ident not in times:
                continue
            ref, pitch, energy = features(path)
            gen, f0, power = features(folder / (ident + ".wav"))
            data = {
                "id": ident,
                "similarity": float(ref @ gen),
                "pitch_error": abs(float(np.median(pitch) - np.median(f0))),
                "pitch_r": corr(pitch, f0),
                "energy_r": corr(energy, power),
                "ref_pitch": float(np.median(pitch)),
                "gen_pitch": float(np.median(f0)),
            }
            print(json.dumps(data), file=out)


def report(folder):
    times = jsonlines(folder / "times.jsonl")
    feats = jsonlines(folder / "acoustic.jsonl")
    transcript = folder / "heard.jsonl"
    heard = jsonlines(transcript) if transcript.exists() else {}
    summary(folder.name, times, feats, heard)


def summary(name, times, feats, heard):
    targets = {
        i: t for i, _, _, t in panel() if i.split("-")[0].isdigit() and i in times
    }

    def avg(key):
        return round(float(np.mean([feats[i][key] for i in targets])), 3)

    def cer(lang):
        ids = [i for i in targets if (lang == "all" or i.endswith("-" + lang))]
        if not ids or not all(i in heard for i in ids):
            return None
        pairs = [(normal(targets[i]), normal(heard[i]["heard"])) for i in ids]
        return round(
            100 * sum(distance(a, b) for a, b in pairs) / sum(len(a) for a, b in pairs),
            1,
        )

    ms = [times[i]["ms"] for i in targets]
    rtf = np.median([times[i]["ms"] / 1000 / times[i]["seconds"] for i in targets])
    diffs = [
        feats["fast-" + lang]["gen_pitch"] - feats["slow-" + lang]["gen_pitch"]
        for lang in LANGS
        if "fast-" + lang in feats and "slow-" + lang in feats
    ]
    print(
        name,
        len(targets),
        *map(round, np.percentile(ms, [50, 95])),
        round(float(rtf), 3),
        *[avg(k) for k in ("similarity", "pitch_error", "pitch_r", "energy_r")],
        round(float(np.mean(diffs)), 2) if diffs else "-",
        *[cer(l) for l in ("all", *LANGS)],
        flush=True,
    )


def routed():
    """Retrospective only. No timing penalty for loading/swapping the two models."""

    def select(filename):
        chosen = {}
        for name, targets in [("dh", ("hi", "ta")), ("dhee", ("ml", "en"))]:
            rows = jsonlines(ROOT / f"{name}-8-cuda-tf32" / filename)
            chosen.update({i: r for i, r in rows.items() if i.split("-")[1] in targets})
        if len(chosen) != 32:
            raise ValueError("Incomplete routing panel")
        return chosen

    summary(
        "simulated-route",
        select("times.jsonl"),
        select("acoustic.jsonl"),
        select("heard.jsonl"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--route", action="store_true")
    args = parser.parse_args()
    features = None
    print(
        "model n ms50 ms95 RTF cosine pitch-err pitch-r energy-r style-delta CER en ml ta hi"
    )
    for name in args.names:
        folder = ROOT / name
        if args.refresh or not (folder / "acoustic.jsonl").exists():
            if features is None:
                features = extractor()
            acoustic(folder, features)
        report(folder)
    if args.route:
        routed()
