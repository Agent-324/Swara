"""Select an encoder on development recordings, then evaluate a frozen checkpoint."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from filecmp import cmp
from time import perf_counter

import numpy as np

from acoustic_ml import verify_encoder
from acoustic_panel import STORE, checked, read
from adapt_eval import direct, evaluate, live, sample, summarize
from adapt_ml import load_audio, normalized
from adapt_panel import manifest
from compare_streams import latin
from score_speakers import score
from shruti_review import FILES, ROOT
from speaker_panel import terms

PACK = ROOT / "ml-encoder"
OPTIONS = ["tune-1", "tune-2", "tune-4"]


def rank(scores, key):
    mixed, control, _ = scores[key]
    base, ctrl, _ = scores["stock"]
    # Prefer gains that preserve word accuracy and untagged controls.
    passes = (
        mixed["hits"] > base["hits"]
        and mixed["wer"] <= base["wer"]
        and control["latin"] <= ctrl["latin"]
        and control["wer"] <= ctrl["wer"]
    )
    return (
        not passes,
        mixed["wer"] + control["wer"] * 0.5,
        -mixed["hits"],
        mixed["latin"],
    )


def select():
    rows = [r for r in manifest() if r["split"] == "dev"]
    keys = ["stock", *OPTIONS]
    scores = {}

    def run(k):
        return evaluate(
            rows, direct(rows, None if k == "stock" else (STORE / k).resolve())
        )

    with ThreadPoolExecutor(3) as pool:
        for k, stats in zip(keys, pool.map(run, keys)):
            scores[k] = stats
            print(k, *(summarize(t) for t in stats if t["n"]), flush=True)
    choice = min(OPTIONS, key=lambda k: rank(scores, k))
    print(
        "Experimental checkpoint",
        choice,
        "passed",
        not rank(scores, choice)[0],
        flush=True,
    )
    with (STORE / "choice.json").open("x") as f:
        json.dump({"choice": choice, "scores": scores}, f)


def selected():
    result = json.loads((STORE / "choice.json").read_text())
    choice = result["choice"]
    if choice != min(OPTIONS, key=lambda k: rank(result["scores"], k)):
        raise ValueError("Unexpected checkpoint")
    return STORE / choice


def install():
    path = selected()
    verify_encoder(path)
    PACK.mkdir(exist_ok=False)
    for name in FILES:
        shutil.copyfile(path / name, PACK / name)


def test_rows():
    data = checked(read("first") + read("second") + read("tamil"))
    rows = [r for r in data if r["split"] == "test"]
    if len(sample(rows)) != 20:
        raise ValueError("Need ten mixed recordings per language for the call test")
    return rows


def timing(rows):
    from shruti_onnx import Shruti

    models = [Shruti(p, threads=2) for p in (ROOT / "ml", PACK)]
    for model in models:
        model.encode(np.full(16000, 0.001, dtype=np.float32))
    values = [[], []]
    for i, row in enumerate(r for r in rows if r["lang"] == "ml" and r["mixed"]):
        x = normalized(load_audio(row, STORE))
        for trial in range(4):
            for j in ((i + trial) % 2, 1 - (i + trial) % 2):
                start = perf_counter()
                models[j].encode(x)
                values[j].append(1000 * (perf_counter() - start))
    for t in values:
        print(
            len(t), "encoder including frontend ms p50 p95", np.percentile(t, [50, 95])
        )
    return values


def benchmark(mode):
    rows = test_rows()
    if mode in ("after", "compute", "adapted") and not all(
        cmp(selected() / name, PACK / name, shallow=False) for name in FILES
    ):
        raise ValueError("Installed pack differs from development choice")
    if mode == "compute":
        out = timing(rows)
    elif mode in ("before", "after"):
        rows = sample(rows)
        out = live(rows, False, encoder=mode == "after", directory=STORE)
    else:
        out = direct(rows, PACK.resolve() if mode == "adapted" else None, STORE)
    if mode != "compute":
        print(mode, *(summarize(t) for t in evaluate(rows, out) if t["n"]))
    (STORE / (mode + ".json")).write_text(json.dumps(out), encoding="utf8")


def paired_changes(rows, baseline, adapted):
    """Bootstrap speakers together with their paired word counts."""
    differences = []
    gained = lost = 0
    for row, a, b in zip(rows, baseline, adapted, strict=True):
        if row["lang"] != "ml" or not row["mixed"]:
            continue
        words = terms(row["refs"][0])
        before, after = (latin(p["text"]) & words for p in (a, b))
        gained += sum((after - before).values())
        lost += sum((before - after).values())
        differences.append(
            (
                score(row, b["text"])["wer"] - score(row, a["text"])["wer"],
                sum(after.values()) - sum(before.values()),
                sum(words.values()),
            )
        )
    n = len(differences)
    sample_ids = np.random.default_rng(880).integers(0, n, (10000, n))
    changes = np.array(differences)[sample_ids].sum(1)
    return (
        gained,
        lost,
        np.percentile(changes[:, 0] * 100 / n, [2.5, 97.5]),
        np.percentile(changes[:, 1] * 100 / changes[:, 2], [2.5, 97.5]),
    )


def report():
    rows = test_rows()
    for group, keys in (
        (rows, ("stock", "adapted")),
        (sample(rows), ("before", "after")),
    ):
        paired = []
        for k in keys:
            out = read(k)
            paired.append(out)
            print(k, *(summarize(t) for t in evaluate(group, out) if t["n"]))
            if "first_ms" in out[0]:
                for key in ("first_ms", "stable_ms", "tail_ms"):
                    values = [p[key] for p in out if p[key] is not None]
                    print(key, len(values), np.percentile(values, [50, 95]))
        print(
            "ML gained, lost, WER and recall change intervals (pp)",
            paired_changes(group, *paired),
        )
        for lang in ("ml", "ta"):
            part = [(a, b) for r, a, b in zip(group, *paired) if r["lang"] == lang]
            print(
                lang,
                "changed",
                sum(a["text"] != b["text"] for a, b in part),
                "changed source",
                sum(a.get("source") != b.get("source") for a, b in part),
            )
    for t in read("compute"):
        print(len(t), "encoder ms p50 p95", np.percentile(t, [50, 95]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "select",
            "install",
            "stock",
            "adapted",
            "compute",
            "before",
            "after",
            "report",
        ],
    )
    mode = parser.parse_args().mode
    if mode in ("select", "install", "report"):
        {"select": select, "install": install, "report": report}[mode]()
    else:
        benchmark(mode)
