"""Select on development speakers only, then compare on separate speakers."""

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from urllib.request import urlopen

import numpy as np

from adapt_ml import load_audio, normalized, verify_pack
from adapt_panel import WORK, manifest
from compare_streams import gama, latin, metrics
from score_speakers import score
from shruti_review import FILES, ROOT

VARIANTS = [f"switch-{r}-{c}" for r in (1, 5) for c in (1, 3)]


def results(rows):
    totals = Counter()
    for r, text in rows:
        totals.update(score(r, text))
        totals["latin"] += sum(latin(text).values())
    return totals


def summarize(t):
    return (
        f"{t['hits']}/{t['total']} English, {t['latin']} Latin, "
        f"{t['both']}/{t['mixed']} mixed, WER {100 * t['wer'] / t['n']:.2f}, "
        f"CER {100 * t['cer'] / t['n']:.2f}"
    )


def direct(rows, variant, directory=WORK):
    from shruti_onnx import Shruti

    models = {
        lang: Shruti(
            WORK / variant if variant and lang == "ml" else ROOT / lang, threads=2
        )
        for lang in {r["lang"] for r in rows}
    }
    return [
        {
            "id": r["id"],
            "sha": r["sha"],
            "text": models[r["lang"]].transcribe(
                normalized(load_audio(r, directory)), beams=1
            )["text"],
        }
        for r in rows
    ]


def evaluate(rows, outputs):
    if len(rows) != len(outputs) or any(
        (r["id"], r["sha"]) != (p["id"], p["sha"]) for r, p in zip(rows, outputs)
    ):
        raise ValueError("Prediction does not match manifest")
    return [
        results(
            [
                (r, p["text"])
                for r, p in zip(rows, outputs)
                if (r["lang"], r["mixed"]) == key
            ]
        )
        for key in [("ml", True), ("ml", False), ("ta", True)]
    ]


def choose(scores):
    mixed, ctrl, _ = scores["stock"]
    valid = []
    for name in VARIANTS:
        m, c, _ = scores[name]
        if (
            m["hits"] > mixed["hits"]
            and m["wer"] <= mixed["wer"]
            and c["latin"] <= ctrl["latin"]
            and c["wer"] <= ctrl["wer"]
        ):
            valid.append(name)
    return (
        min(valid, key=lambda k: (-scores[k][0]["hits"], scores[k][0]["wer"]))
        if valid
        else None
    )


def select():
    rows = [r for r in manifest() if r["split"] == "dev"]
    with ThreadPoolExecutor(3) as pool:
        keys = ["stock"] + VARIANTS
        scores = {}
        for key, out in zip(
            keys, pool.map(lambda k: direct(rows, None if k == "stock" else k), keys)
        ):
            scores[key] = evaluate(rows, out)
            print(key, summarize(scores[key][0]), summarize(scores[key][1]), flush=True)
    winner = choose(scores)
    print("Selected", winner)
    with (WORK / "choice.json").open("x") as f:
        json.dump({"winner": winner, "scores": scores}, f)


def live(rows, enabled, *, encoder=False, directory=WORK):
    with urlopen("http://127.0.0.1:8765/engines", timeout=3) as response:
        status = json.load(response)
    if not status["shrutiPrimary"] or status.get("mlAdapted", False) != enabled:
        raise RuntimeError("Wrong live worker or model")
    if status.get("mlEncoder", False) != encoder:
        raise RuntimeError("Wrong acoustic encoder")
    if enabled:
        confirm_installation()
    outputs = []
    for r in rows:
        x = load_audio(r, directory)
        info = {}
        events, _ = gama(x, "auto", primary=True, metadata=info)
        m = metrics(events, "", len(x) / 16000)
        outputs.append(
            dict(
                id=r["id"],
                sha=r["sha"],
                source=info["source"],
                decision=info["decision"],
                strong=info.get("strong",False),
                ready=info["ready"],
                pair=info["pair"],
                **{k: m[k] for k in ["text", "first_ms", "stable_ms", "tail_ms"]},
            )
        )
        print("Live replay", len(outputs), "/", len(rows), flush=True)
    return outputs


def sample(rows):
    return [r for r in rows if r["mixed"] and int(r["id"][-4:]) < 10]


def install():
    selection = json.loads((WORK / "choice.json").read_text())
    choice = selection["winner"]
    if choice not in VARIANTS or choose(selection["scores"]) != choice:
        raise ValueError("No validated pack")
    verify_pack(WORK / choice)
    directory = ROOT / "ml-adapted"
    directory.mkdir(exist_ok=False)
    for name in FILES:
        shutil.copyfile(WORK / choice / name, directory / name)


def confirm_installation():
    from filecmp import cmp

    choice = json.loads((WORK / "choice.json").read_text())["winner"]
    if choice not in VARIANTS or not all(
        cmp(WORK / choice / name, ROOT / "ml-adapted" / name, shallow=False)
        for name in FILES
    ):
        raise ValueError("Installed pack differs from the selected decoder")


def decoder_timing():
    """Time paired CPU decodes, excluding model loading and disk access."""
    from shruti_onnx import Shruti

    confirm_installation()
    rows = [
        r
        for r in manifest()
        if r["split"] == "test" and r["lang"] == "ml" and r["mixed"]
    ]
    models = [Shruti(ROOT / folder, threads=2) for folder in ("ml", "ml-adapted")]
    elapsed = [[], []]
    for model in models:
        model.transcribe(np.full(8000, 0.002, dtype=np.float32), beams=1)
    for i, row in enumerate(rows):
        x = normalized(load_audio(row))
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            models[j].transcribe(x, beams=1)
            elapsed[j].append((perf_counter() - start) * 1000)
    for label, values in zip(("stock", "adapted"), elapsed):
        print(
            label, len(values), "decoder ms p50, p95", np.percentile(values, [50, 95])
        )
    (WORK / "compute.json").write_text(json.dumps(elapsed), encoding="utf8")


def test(mode):
    rows = [r for r in manifest() if r["split"] == "test"]
    if mode in ("before", "after"):
        out = live(sample(rows), mode == "after")
        (WORK / (mode + ".json")).write_text(json.dumps(out), encoding="utf8")
        return
    choice = json.loads((WORK / "choice.json").read_text())["winner"]
    if choice not in VARIANTS:
        raise RuntimeError("No variant passed the development checks")
    for name in ("stock", choice):
        out = direct(rows, None if name == "stock" else name)
        (WORK / (name + ".json")).write_text(json.dumps(out), encoding="utf8")
        print(name, [summarize(t) for t in evaluate(rows, out)], flush=True)


def report():
    rows = [r for r in manifest() if r["split"] == "test"]
    choice = json.loads((WORK / "choice.json").read_text())["winner"]
    for group, keys in ((rows, ("stock", choice)), (sample(rows), ("before", "after"))):
        paired = []
        for k in keys:
            out = json.loads((WORK / (k + ".json")).read_text())
            paired.append(out)
            print(k, [summarize(t) for t in evaluate(group, out) if t["n"]])
            if "first_ms" in out[0]:
                print(Counter(p["source"] for p in out))
                for key in ["first_ms", "stable_ms", "tail_ms"]:
                    print(
                        key,
                        np.percentile(
                            [p[key] for p in out if p[key] is not None], [50, 95]
                        ),
                    )
        for lang in ("ml", "ta"):
            diffs = [
                (r, a, b)
                for r, a, b in zip(group, *paired)
                if r["lang"] == lang and a["text"] != b["text"]
            ]
            movement = [
                score(r, b["text"])["hits"] - score(r, a["text"])["hits"]
                for r, a, b in diffs
            ]
            print(lang, "changed", len(diffs), "net by clip", Counter(movement))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["select", "direct", "install", "before", "after", "report", "compute"],
    )
    mode = parser.parse_args().mode
    if mode == "select":
        select()
    elif mode == "install":
        install()
    elif mode == "report":
        report()
    elif mode == "compute":
        decoder_timing()
    else:
        test(mode)
