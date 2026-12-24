"""Run one translation engine at a time, without sending text to hosted APIs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from local import ROOT, Bodhan, Indic, Nllb, translate
from sacrebleu.metrics import CHRF


def run(model, cases):
    for row in (cases[0], cases[12]):
        model.translate(row["current"], row["source"], row["target"])
    for i, row in enumerate(cases, 1):
        for context in [False, True] if row["previous"] else [False]:
            t = perf_counter()
            output = translate(
                model,
                row["current"],
                row["source"],
                row["target"],
                row["previous"] if context else "",
            )
            yield {
                "id": i,
                "context": context,
                "output": output,
                "ms": round(1000 * (perf_counter() - t)),
            }


# Narrow sense check for three contrastive pairs. These are cues,
# not a general measure of translation quality or fluency.
SENSES = {
    25: ("കര", "തീര"),
    26: ("ബാങ്ക",),
    27: ("வௌவா", "வெளவா", "வவ்வா"),
    28: ("மட்டை", "பேட்"),
    29: ("तारीख", "तिथि", "तारीख़"),
    30: ("खजूर",),
}


def senses(rows, with_context):
    matches = []
    for row in rows:
        i = row["id"]
        if i in SENSES and row["context"] == with_context:
            matches.append(any(key in row["output"] for key in SENSES[i]))
    return sum(matches), len(matches)


def report(rows, cases):
    print("sense matches", senses(rows, False), senses(rows, True))
    for label, lo, hi, ctx in [
        ("mixed-en", 1, 12, False),
        ("en-indic", 13, 18, False),
        ("cross", 19, 24, False),
        ("core", 1, 24, False),
        ("alone", 25, 30, False),
        ("context", 25, 30, True),
    ]:
        group = [r for r in rows if lo <= r["id"] <= hi and r["context"] == ctx]
        assert len(group) == hi - lo + 1
        times = [r["ms"] for r in group]
        score = CHRF(word_order=2).corpus_score(
            [r["output"] for r in group],
            [[cases[r["id"] - 1]["reference"] for r in group]],
        )
        print(
            label, round(score.score, 1), median(times), round(np.percentile(times, 95))
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["nllb", "indic", "bodhan", "direct"])
    p.add_argument("--beam", type=int, default=3)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    with Path(__file__).with_name("calls.tsv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f, delimiter="\t"))
    path = ROOT / (
        args.engine + ".jsonl"
        if args.engine in ("bodhan", "direct")
        else args.engine + "-" + args.device + str(args.beam) + ".jsonl"
    )
    if not args.report:
        model = (
            Bodhan(direct=args.engine == "direct")
            if args.engine in ("bodhan", "direct")
            else (Nllb if args.engine == "nllb" else Indic)(args.device, args.beam)
        )
        with path.open("w", encoding="utf8") as f:
            for item in run(model, cases):
                print(json.dumps(item), file=f, flush=True)
    report(list(map(json.loads, path.read_text().splitlines())), cases)
