"""Render matched speech on the release checkout. All recordings stay local."""

import argparse
import io
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path.cwd() / ".asr-panel"
OUT = ROOT / "voice-trial"


def examples(panel):
    folder = ROOT / "interpret"
    if panel == "human":
        folder = ROOT / "tts/bilingual"
        for row in json.loads((folder / "index.json").read_text(encoding="utf8")):
            if row["lang"] == "ml":
                yield (
                    row["id"],
                    folder / (row["id"] + ".ref.wav"),
                    row["src"],
                    row["tgt"],
                    "ml",
                )
    elif panel in {"pilot", "spoken"}:
        pilot = json.loads((folder / "en-90-pilot.json").read_text(encoding="utf8"))
        for i, row in enumerate(pilot["lines"]):
            x, sr = sf.read(
                folder / "en-90-pilot.input.wav",
                dtype="float32",
                start=1280 * (row["onset"] - 1),
                frames=1280 * (row["last"] - row["onset"] + 1),
                fill_value=0,
            )
            assert sr == 16000
            yield f"pilot{i:02}", x, row["text"], row["translation"], "ml"
    elif panel == "synthetic":
        from scipy.signal import resample_poly

        pairs = (
            Path(__file__)
            .with_name("interpret_samples.tsv")
            .read_text(encoding="utf-8-sig")
            .splitlines()
        )
        for src in ["en", "ml"]:
            target = "ml" if src == "en" else "en"
            for i in range(0, 16, 2):
                pieces = []
                labels = []
                for j in (i, i + 1):
                    ref, rate = sf.read(folder / f"{src}-{j}.wav", dtype="float32")
                    ref = resample_poly(ref, 16000, rate)
                    active = np.flatnonzero(np.abs(ref) > 0.002)
                    pieces.append(ref[max(0, active[0] - 640) : active[-1] + 640])
                    labels.append(pairs[j].split("\t"))
                audio = np.concatenate(
                    [pieces[0], np.zeros(2400, dtype="f"), pieces[1]]
                )
                a, b = (" ".join(line) for line in zip(*labels, strict=True))
                if src == "ml":
                    a, b = b, a
                yield f"{src}{i:02}", audio, a, b, target
    else:
        raise ValueError("Unknown panel")


def prepare(panel, *, cloud=False):
    if cloud and panel != "synthetic":
        raise ValueError("Only paired synthetic fixtures can be sent to Modal")
    folder = OUT / ("cloud" if cloud else panel)
    if (panel == "spoken" and (folder / "key.json").exists()) or (
        panel == "speakers" and folder.exists()
    ):
        raise FileExistsError(
            "Preserve existing blind ratings. Use a fresh panel folder."
        )
    reviewed = {}
    if panel == "speakers":
        from voice_inputs import recordings

        items, reviewed = recordings(ROOT / "voice-inputs")
    else:
        items = examples(panel)
    (folder / "ref").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, ref, source, translation, target in items:
        if isinstance(ref, Path):
            ref, sr = sf.read(ref, dtype="float32")
            assert sr == 16000
        if ref.ndim != 1 or not 3200 <= len(ref) <= 128000:
            raise ValueError(f"Invalid reference {name}")
        sf.write(folder / "ref" / (name + ".wav"), ref, 16000, subtype="PCM_16")
        rows.append(
            {
                "id": name,
                "source": "en" if target == "ml" else "ml",
                "target": target,
                "text": source,
                "translation": translation,
            }
        )
    if panel == "spoken" or reviewed:
        from spoken_ml import alternative

        for row in rows:
            row["translations"] = {
                "baseline": row["translation"],
                "tuned": reviewed[row["id"]] if reviewed else alternative(row),
            }
    (folder / "cases.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf8"
    )
    return rows


def render(panel, device):
    import torch
    from turn_audio import render_turn

    from tts.engines import Cloner
    from tts.fast_decoder import TextCondition
    from tts.live import synthesize
    from tts.sampler import VoiceSampler

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    folder = OUT / panel
    rows = prepare(panel)
    engine = Cloner("dh", device)
    net = engine.net
    net.forward_text_inference_gt_duration = TextCondition(net, False)
    net.solver.sample = VoiceSampler(net.solver, device)
    records = []
    for i, row in enumerate([rows[0], *rows], -1):
        name = row["id"] + ".wav"
        x, _ = sf.read(folder / "ref" / name, dtype="float32")
        arms = ["baseline", "tuned"] if i % 2 == 0 else ["tuned", "baseline"]
        for arm in arms:
            if i < 0 and arm == "tuned":
                continue
            synth = partial(
                synthesize, adaptive_ml=arm == "tuned" and "translations" not in row
            )
            turn = {
                "text": row["text"],
                "target": row["target"],
                "translation": row.get("translations", {}).get(arm, row["translation"]),
            }
            start = time.perf_counter()
            wav = render_turn(engine, turn, x, synth, True)
            elapsed = time.perf_counter() - start
            if i < 0:
                continue
            (folder / arm).mkdir(exist_ok=True)
            (folder / arm / name).write_bytes(wav)
            records.append(
                {
                    "id": row["id"],
                    "arm": arm,
                    "seconds": sf.info(io.BytesIO(wav)).duration,
                    "elapsed": elapsed,
                    "source": len(x) / 16000,
                }
            )
        print(row["id"], round(elapsed, 3), flush=True)
    (folder / "dh.json").write_text(json.dumps(records), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "panel", choices=["human", "pilot", "synthetic", "spoken", "speakers"]
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    render(args.panel, args.device)
