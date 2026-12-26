"""Replay written cases through the local API and report browser timing samples."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np
from bench import report, senses
from local import ROOT

PANEL = ROOT.parent / "live-mt"


def post(text, target, previous=None):
    body = {"text": text, "target": target, "previous": previous}
    req = Request(
        "http://127.0.0.1:8765/translate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:8765"},
    )
    with urlopen(req, timeout=10) as response:
        return json.load(response)


def written():
    with Path(__file__).with_name("calls.tsv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f, delimiter="\t"))
    rows = []
    for i, case in enumerate(cases, 1):
        target = case["target"]
        previous = None
        for context in [False, True] if case["previous"] else [False]:
            if context:
                prior = case["previous"]
                previous = {
                    "text": prior,
                    "target": target,
                    "translation": post(prior, target)["translation"],
                }
            start = perf_counter()
            result = post(case["current"], target, previous)
            rows.append(
                {
                    "id": i,
                    "context": context,
                    "used": result["context"],
                    "output": result["translation"],
                    "ms": round(1000 * (perf_counter() - start)),
                }
            )
    PANEL.mkdir(parents=True, exist_ok=True)
    (PANEL / "written.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
    )
    report(rows, cases)


def timings(name, clips):
    turns = [t for c in clips for t in c["translated"]]
    print(
        name,
        "clips",
        len(clips),
        "finals",
        sum(len(c["spoken"]) for c in clips),
        "translations",
        len(turns),
        "early",
        sum(t["early"] for t in turns),
    )
    for label, values in [
        ("ASR first", [c["first"] for c in clips]),
        ("ASR final", [c["tail"] for c in clips]),
        ("Translation after speech", [t["tail"] for t in turns]),
        (
            "Added after final",
            [
                c["translated"][-1]["tail"] - c["tail"]
                for c in clips
                if c["translated"] and c["tail"] is not None
            ],
        ),
    ]:
        times = [v for v in values if v is not None]
        if times:
            print(label, "p50", median(times), "p95", round(np.percentile(times, 95)))
    if name == "integrated":
        print(
            "context hits",
            senses(
                [
                    {
                        "id": c["id"],
                        "context": True,
                        "output": c["translated"][-1]["translation"],
                    }
                    for c in clips
                    if c["id"] >= 25 and c["translated"]
                ],
                True,
            ),
        )
        timings("mixed", [c for c in clips if c["id"] <= 12])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--written",
        action="store_true",
        help="Send the 30 written examples to a running local Swara server.",
    )
    if parser.parse_args().written:
        written()
    for file in PANEL.glob("*.json"):
        if file.stem.endswith(("integrated", "asr")):
            timings(file.stem, json.loads(file.read_text(encoding="utf8")))
