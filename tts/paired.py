"""Paired, offline evaluation of the live worker on synthetic speech."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from cases import ROOT, panel
from score import corr, distance, extractor, normal

OUTPUT = ROOT / "delivery-eval"
MODES = ("base", "updated")


def modes(name):
    return (
        (*MODES, "adapter")
        if name.endswith("-ml") and (OUTPUT / "adapter.json").is_file()
        else MODES
    )


def decoder_inputs():
    # The development run used panel 2/3 for English, 5/7 for Hindi, 9/10
    # for Tamil, and the first twelve prompts of the old Malayalam panel.
    for name, path, src, target in panel():
        if name in ("5-en", "7-en", "9-en", "10-en") or name.startswith(
            ("slow-", "fast-")
        ):
            yield name, path, src, target
    with Path(__file__).with_name("decoder.tsv").open(encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            for lang in ("ml", "ta", "hi"):
                yield (
                    f"call{i}-{lang}",
                    ROOT / f"refs/decoder-{i}.wav",
                    row["text"],
                    row[lang],
                )


def inputs():
    if "decoder" in MODES:
        yield from decoder_inputs()
        return
    for name, path, src, target in panel():
        if name.startswith(("fast", "slow")) or name.endswith("-ml"):
            continue
        yield name, path, src, target
    with Path(__file__).with_name("pronunciation.tsv").open(encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            yield (
                f"new{i}-ml",
                ROOT / f"refs/pron-{i}.wav",
                row["text"],
                row["translation"],
            )


def render(repeats, adapter, strength, decoder=None):
    import torch
    from scipy.signal import resample_poly

    from tts.engines import Cloner
    from tts.fast_decoder import TextCondition, accelerate
    from tts.live import synthesize
    from tts.pronunciation import install
    from tts.sampler import VoiceSampler

    if repeats < 1:
        raise ValueError("At least one round is required")
    OUTPUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Cloner("dh", "cuda")
    net = model.net
    cond = TextCondition(net, True)
    net.forward_text_inference_gt_duration = cond
    mapping = {}
    metadata = OUTPUT / "adapter.json"
    if adapter:
        mapping = install(model, adapter, strength)
        metadata.write_text(json.dumps({"adapter": adapter.name, "strength": strength}))
    else:
        metadata.unlink(missing_ok=True)
    (OUTPUT / "errors.json").unlink(missing_ok=True)
    (OUTPUT / "timings.json").unlink(missing_ok=True)
    if "decoder" in MODES:
        from tts.decoder import load

        bank = load(net, strong=decoder == "strong")
    accelerate(net)
    original = net.solver.sample
    updated = VoiceSampler(net.solver, "cuda")
    warm = torch.sin(torch.arange(48000) * 0.05)
    for n in [1, 2]:
        model.speak(warm.repeat(n), "Can you hear me?", "Yes I can.", 8, 2.0 * n)
    cases = []
    timings = []
    for name, path, text, target in inputs():
        x, sr = sf.read(path, dtype="float32")
        x = resample_poly(x, 16000, sr).astype("<f4")
        sf.write(OUTPUT / f"{name}.ref.wav", x, 16000, subtype="FLOAT")
        meta = {"text": text, "translation": target, "target": name.split("-")[-1]}
        packet = json.dumps(meta).encode() + b"\n" + x.tobytes()
        cases.append((name, packet))

    def run(packet, mode):
        adapted = mode != "base"
        if "decoder" in MODES:
            # All three use the shipping cached sampler. Restore the original
            # weights for each default measurement, including after target changes.
            model.decoder_weights = bank if mode != "default" else None
            if mode == "default":
                bank.use("base")
        net.solver.sample = updated if adapted else original
        cond.malayalam = mapping if mode == "adapter" else {}
        start = time.perf_counter()
        audio = synthesize(
            model,
            packet,
            expressive=mode in ("updated", "adapter", "combined"),
            cached=adapted,
        )
        return audio, (time.perf_counter() - start) * 1000

    for mode in MODES:
        run(cases[0][1], mode)
    for rep in range(repeats):
        for j, (name, packet) in enumerate(cases):
            options = modes(name)
            for mode in options if (rep + j) % 2 else options[::-1]:
                audio, elapsed = run(packet, mode)
                if not rep:
                    (OUTPUT / f"{name}.{mode}.wav").write_bytes(audio)
                timings.append({"name": name, "mode": mode, "ms": elapsed})
        print("paired round", rep + 1, flush=True)
    (OUTPUT / "timings.json").write_text(json.dumps(timings))


def judge():
    import os
    import sys

    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    for folder in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
    model = WhisperModel(
        "turbo", device="cuda", compute_type="float16", local_files_only=True
    )
    scores = {}
    for name, _, _, target in inputs():
        for mode in modes(name):
            key = f"{name}.{mode}"
            x, sr = sf.read(OUTPUT / f"{key}.wav", dtype="float32")
            parts, _ = model.transcribe(
                resample_poly(x, 16000, sr),
                language=name.split("-")[-1],
                beam_size=3,
                temperature=0.0,
                condition_on_previous_text=False,
            )
            heard = normal(" ".join(s.text for s in parts))
            scores[key] = [distance(heard, normal(target)), len(normal(target))]
    (OUTPUT / "errors.json").write_text(json.dumps(scores))


def shruti():
    """Use stock language packs, independent of the Malayalam ASR fine-tune."""
    from scipy.signal import resample_poly

    from shruti_review import recognize

    for lang in ["ml", "ta", "hi"]:
        for mode in modes("group-" + lang):
            edits = total = 0
            per_clip = []
            for name, _, _, target in inputs():
                if not name.endswith("-" + lang):
                    continue
                x, sr = sf.read(OUTPUT / f"{name}.{mode}.wav", dtype="float32")
                heard = recognize(resample_poly(x, 16000, sr), lang)
                if heard is None:
                    raise RuntimeError("Missing or failed Shruti pack for " + lang)
                count = distance(normal(heard), normal(target))
                edits += count
                total += len(normal(target))
                per_clip.append(count)
            print(
                lang,
                mode,
                round(100 * edits / total, 1),
                edits,
                total,
                per_clip,
                flush=True,
            )


def speed_report():
    times = json.loads((OUTPUT / "timings.json").read_text())
    names = [name for name, *_ in inputs()]
    different = [
        name
        for name in names
        if (OUTPUT / f"{name}.base.wav").read_bytes()
        != (OUTPUT / f"{name}.default.wav").read_bytes()
    ]
    print("Different waveforms", len(different), "of", len(names), different)
    for mode in MODES:
        ms = [t["ms"] for t in times if t["mode"] == mode]
        print(mode, "median and p95 ms", np.percentile(ms, [50, 95]).round(1))


def report():
    measure = extractor()
    times = json.loads((OUTPUT / "timings.json").read_text())
    errors = json.loads((OUTPUT / "errors.json").read_text())
    print(
        "lang mode n CER% speaker pitch-corr energy-corr pitch-error-st p50-ms p95-ms"
    )
    for lang in ("ml", "ta", "hi", "en", "all"):
        names = [
            name for name, *_ in inputs() if lang == "all" or name.endswith("-" + lang)
        ]
        for mode in modes("group-" + lang):
            scores = []
            for name in names:
                key = f"{name}.{mode}"
                r, p, e = measure(OUTPUT / f"{name}.ref.wav")
                v, q, h = measure(OUTPUT / f"{key}.wav")
                scores.append(
                    [r @ v, corr(p, q), corr(e, h), abs(np.median(p) - np.median(q))]
                )
            ms = [t["ms"] for t in times if t["name"] in names and t["mode"] == mode]
            edits, total = np.sum([errors[f"{name}.{mode}"] for name in names], axis=0)
            print(
                lang,
                mode,
                len(names),
                round(100 * edits / total, 1),
                *np.mean(scores, axis=0).round(3),
                *np.percentile(ms, [50, 95]).round(1),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["render", "judge", "report", "shruti"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--speed-only", action="store_true")
    p.add_argument("--decoder", choices=["light", "strong"])
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--strength", type=float, default=1.0)
    args = p.parse_args()
    if args.decoder:
        if args.speed_only or args.adapter:
            p.error(
                "Decoder evaluation is separate from the token and speed experiments"
            )
        MODES = ("default", "decoder", "combined")
        OUTPUT = ROOT / (
            "decoder-eval" if args.decoder == "strong" else "decoder-light"
        )
    if args.speed_only:
        if args.adapter:
            p.error("Choose either speed-only or an adapter")
        MODES = ("base", "default")
        OUTPUT = ROOT / "speed-eval"
    if args.command == "render":
        render(args.repeats, args.adapter, args.strength, args.decoder)
    elif args.command == "judge":
        judge()
    elif args.command == "shruti":
        shruti()
    elif args.speed_only:
        speed_report()
    else:
        report()
