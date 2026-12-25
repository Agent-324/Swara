"""Compare translations from matched ASR captions and from written prompts."""

import argparse
import json
import re
from collections import Counter
from statistics import median
from time import perf_counter

from online_google import AUDIO_IDS, CASES, OUT


def read(path):
    if not path.is_file():
        return {}
    rows = map(json.loads, path.read_text(encoding="utf8").splitlines())
    return {
        r["id"]: r
        for r in rows
        if not r.get("context") and not r.get("partial") and r.get("output")
    }


def offline(engine):
    from public_panel import CASCADES
    from translation.local import Bodhan, Indic, Nllb

    model = (
        Bodhan(direct=True)
        if engine == "direct"
        else {"indic": Indic, "nllb": Nllb}[engine]("cpu", 1)
    )
    model.translate(CASES[0]["current"], "ml", "en")
    for name in CASCADES:
        source = read(OUT / (name + ".jsonl"))
        path = OUT / f"{engine}-{name}.jsonl"
        done = read(path)
        for i, cap in source.items():
            if i not in AUDIO_IDS or i in done:
                continue
            start = perf_counter()
            out = model.translate(cap["output"], CASES[i - 1]["source"], "en")
            ms = round(1000 * (perf_counter() - start))
            with path.open("a", encoding="utf8") as f:
                print(json.dumps({"id": i, "output": out, "ms": ms}), file=f)
            print(engine, name, i, ms, out[:80], flush=True)


def latin(text):
    return Counter(re.findall("[a-z]+", text.lower()))


def script_scores(rows):
    native = {"ml": "[ഀ-ൿ]", "ta": "[஀-௿]", "hi": "[ऀ-ॿ]"}
    mixed = count = hits = total = 0
    for i, row in rows.items():
        case = CASES[i - 1]
        expected = latin(case["current"])
        if not expected:
            continue
        text = row["output"]
        if isinstance(text, list):
            text = text[0]
        actual = latin(text)
        count += 1
        mixed += int(bool(actual and re.search(native[case["source"]], text)))
        hits += sum((expected & actual).values())
        total += sum(expected.values())
    return mixed, count, hits, total


def matched(models, ids):
    return (
        sorted(set(ids).intersection(*(set(m) for m in models.values())))
        if models
        else []
    )


def report():
    from sacrebleu.metrics import CHRF

    from public_panel import CASCADES

    chrf = CHRF(word_order=2)

    def compare(names, subset):
        models = {}
        for name in names:
            folder = (
                OUT.parent / "mt"
                if name in ("direct", "indic-cpu1", "nllb-cpu1")
                else OUT
            )
            rows = read(folder / (name + ".jsonl"))
            if rows:
                models[name] = rows
        ids = matched(models, subset)
        if not ids:
            return
        print("Matched", ids)
        for name, rows in models.items():
            pred = [rows[i]["output"] for i in ids]
            refs = [CASES[i - 1]["reference"] for i in ids]
            print(
                name,
                round(chrf.corpus_score(pred, [refs]).score, 1),
                median(rows[i]["ms"] for i in ids),
            )

    print("Translation: chrF++ and median request ms")
    local = ["direct", "indic-cpu1", "nllb-cpu1", "memory"]
    lite = "mt-gemini-3.5-flash-lite"
    for names in (
        local,
        [*local, lite],
        [*local, "translate4"],
        [*local, lite, "translate4", "mt-gemini-2.5-flash"],
    ):
        if (OUT / (names[-1] + ".jsonl")).exists() or names == local:
            compare(names, range(1, 25))
    print(
        "ASR: ids, (mixed, eligible, Latin hits, expected), median ms. Cascades below each ASR."
    )
    for name in (
        *CASCADES,
        "indic",
        "iitm",
        "live-pair-gemini-transcribe-live-1",
        "qwen",
        "whisper",
        "asr-gemini-transcribe-1",
        "asr-gemini-3.5-transcribe",
        "prompt-gemini-3.5-flash-lite",
    ):
        rows = read(OUT / (name + ".jsonl"))
        if not rows:
            continue
        print(
            name,
            sorted(rows),
            script_scores(rows),
            {
                field: median(r[field] for r in rows.values())
                for field in ("first", "tail", "ms")
                if all(r.get(field) is not None for r in rows.values())
            },
        )
        compare(
            [engine + "-" + name for engine in ("memory", "indic", "nllb", "direct")],
            AUDIO_IDS,
        )

    for path in OUT.glob("interpret-*.jsonl"):
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
        ]
        times = [r["audio_first"] for r in rows if r.get("audio_first") is not None]
        print(
            path.stem,
            len(rows),
            "partial",
            sum(bool(r.get("partial")) for r in rows),
            "median first audio ms",
            median(times) if times else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", choices=["indic", "nllb", "direct"])
    args = parser.parse_args()
    if args.offline:
        offline(args.offline)
    else:
        report()
