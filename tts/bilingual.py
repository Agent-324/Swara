"""Render matched English ↔ Malayalam listening trials from an offline plan."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from cases import ROOT
from scipy.signal import resample_poly

OUT = ROOT / "bilingual"
ENGINES = ("dh", "dhee")


def bounds(x, sr):
    """10 ms RMS windows. Preserve pauses inside the active span."""
    width = sr // 100
    frames = x[: len(x) // width * width].reshape(-1, width)
    power = (frames**2).mean(axis=1)
    active = np.flatnonzero(power > max(power.max() * 0.002, 1e-9))
    if not active.size:
        raise ValueError("No speech detected")
    return int(active[0]) * width, int(active[-1] + 1) * width


def span(x, sr):
    a, b = bounds(x, sr)
    return round((b - a) / sr, 3)


def render():
    import torch
    from engines import RATE, Cloner
    from human_listen import matched

    from tts.delivery import transfer_pitch
    from tts.fast_decoder import TextCondition, accelerate
    from tts.live import shape, target_seconds, trim_lead
    from tts.sampler import VoiceSampler

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    plan = json.loads((OUT / "plan.json").read_text(encoding="utf8"))
    languages = [row[3] for row in plan]
    count = languages.count("ml")
    if (
        count == 0
        or count % 2
        or len(plan) == count
        or languages != ["ml"] * count + ["en"] * (len(plan) - count)
    ):
        raise ValueError(
            "Place paired English readings first and Malayalam recordings last"
        )
    if any(plan[i][1:3] != plan[i + 1][1:3] for i in range(0, count, 2)):
        raise ValueError("Both English takes must use matching source and target words")
    records = []
    inputs = []
    for i, (file, source, target, lang, emotion) in enumerate(plan):
        path = (OUT / file).resolve()
        if (
            ROOT.resolve() not in path.parents
            or lang not in ("ml", "en")
            or not source
            or not target
        ):
            raise ValueError("Expected local speech and a translated line")
        x, sr = sf.read(path, dtype="float32")
        if x.ndim != 1 or not 0.3 <= len(x) / sr <= 10:
            raise ValueError("Expected short mono audio")
        x = resample_poly(x, 16000, sr)
        a, b = bounds(x, 16000)
        x = x[max(0, a - 1280) : b + 1280]
        name = f"trial-{i:02}"
        sf.write(OUT / f"{name}.ref.wav", matched(x), 16000)
        inputs.append(x)
        records.append(
            {
                "id": name,
                "src": source,
                "tgt": target,
                "lang": lang,
                "emotion": emotion,
                "spans": {"ref": span(x, 16000)},
            }
        )
    for engine in ENGINES:
        model = Cloner(engine, "cuda")
        if engine == "dh":
            model.net.forward_text_inference_gt_duration = TextCondition(
                model.net, True
            )
            accelerate(model.net)
            model.net.solver.sample = VoiceSampler(model.net.solver, "cuda")
        for row, x in zip(records, inputs, strict=True):
            if engine == "dh":
                model.net.forward_text_inference_gt_duration.separate = (
                    row["lang"] == "ml"
                )
            ref = torch.from_numpy(resample_poly(x, 3, 2))
            seconds = target_seconds(len(x) / 16000, row["tgt"], row["lang"])
            y = model.speak(ref, row["src"], row["tgt"], 8, seconds)
            adjusted = transfer_pitch(x, y, expressive=False)
            for key, wave in [
                (engine, y),
                (engine + "-guided", shape(x, trim_lead(adjusted), False)),
            ]:
                wave = matched(wave)
                sf.write(OUT / f"{row['id']}.{key}.wav", wave, RATE)
                row["spans"][key] = span(wave, RATE)
            print(engine, row["id"], row["spans"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (OUT / "index.json").write_text(json.dumps(records), encoding="utf8")


def build():
    rows = json.loads((OUT / "index.json").read_text(encoding="utf8"))
    for row in rows:
        for suffix in ("ref", "dh", "dhee", "dh-guided", "dhee-guided"):
            file = OUT / (row["id"] + "." + suffix + ".wav")
            if sf.info(file).frames < 1000:
                raise ValueError("Missing output")
    page = Path(__file__).with_name("bilingual.html").read_text(encoding="utf8")
    (OUT / "listen.html").write_text(
        page.replace("/*DATA*/[]", json.dumps(rows).replace("<", "\\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["render", "build"])
    if p.parse_args().command == "render":
        render()
    else:
        build()
