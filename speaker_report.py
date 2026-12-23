"""Generate anonymous aggregate results. Keep speaker IDs and text in the private panel."""

import argparse
from collections import defaultdict

import numpy as np

from automatic_review import accept
from score_speakers import panel, read, score


def evaluate(splits, label):
    samples = [row for row in panel() if row["split"] in splits]
    assert len({r["sha"] for r in samples}) == len(samples)
    assert len({(r["split"] == "extra", r["speaker"]) for r in panel()}) == len(panel())
    records = []
    for split in splits:
        suffix = "" if split == "eval" else "-" + split
        smart = read("smart" + label + suffix)
        specialist = read("shruti" + suffix)
        for row in samples:
            if row["split"] != split:
                continue
            live = smart[row["id"]]
            fixed = specialist[row["id"]]
            assert live["sha"] == fixed["sha"] == row["sha"]
            base = live["original"] if live["reviewed"] else live["text"]
            use = live["reviewed"] and accept(base, live["text"], live["pair"])
            if split == "confirm":
                assert use == live["reviewed"]
            texts = [base, live["text"] if use else base, fixed["text"]]
            records.append((row, live, use, [score(row, t) for t in texts]))
    return records


def table(rows, heading):
    print(f"\n## {heading}\n")
    n = len(rows)
    print(
        f"{n} clips across {len({r['district'] for r, *_ in rows})} district labels, "
        f"{sum(r['seconds'] for r, *_ in rows) / 60:.2f} minutes of speech.\n"
    )
    print(
        "| Group | Clips | Reading | CER | WER | English matches | Both scripts | Other Indian script |"
    )
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for lang, name in (("ta", "Tamil"), ("ml", "Malayalam"), (None, "All")):
        group = [scores for r, _, _, scores in rows if not lang or r["lang"] == lang]
        for i, mode in enumerate(("Gama", "Automatic", "Shruti with pair supplied")):

            def total(key, index=i, sample=group):
                return sum(scores[index][key] for scores in sample)

            print(
                f"| {name} | {len(group)} | {mode} | {total('cer') * 100 / len(group):.2f}% "
                f"| {total('wer') * 100 / len(group):.2f}% | {total('hits')}/{total('total')} "
                f"| {total('both')}/{total('mixed')} | {total('other')} |"
            )
    pairs = [(r["lang"], p["pair"]) for r, p, _, _ in rows if p["pair"]]
    print(
        f"\nThe router selected {len(pairs)} pairs, including "
        f"{sum(lang != pair for lang, pair in pairs)} conflicting with the reference. "
        f"{sum(p['ready'] for _, p, _, _ in rows)} suggestions were ready and "
        f"{sum(used for _, _, used, _ in rows)} were applied.\n"
    )
    diffs = np.array([100 * (scores[1]["wer"] - scores[0]["wer"]) for *_, scores in rows])
    low, high = np.percentile(
        np.random.default_rng(713).choice(diffs, (10000, n)).mean(axis=1), [2.5, 97.5]
    )
    print(
        f"Automatic minus Gama WER was {diffs.mean():+.2f} percentage points "
        f"(paired bootstrap 95% interval {low:+.2f} to {high:+.2f}). "
        f"WER fell on {sum(diffs < 0)} clips, rose on {sum(diffs > 0)} and held steady on {sum(diffs == 0)}."
    )


def regions(rows):
    print("\n## Regional variation across the two panels\n")
    print(
        "These descriptive groups combine the initial and fresh samples. Districts with fewer "
        "than 20 clips are pooled within each language. Recording conditions, topic and annotation "
        "can also explain differences.\n"
    )
    by_district = defaultdict(list)
    groups = defaultdict(list)
    for r, _, _, scores in rows:
        by_district[r["lang"], r["district"]].append(scores)
    for (lang, district), sample in by_district.items():
        groups[lang, district if len(sample) >= 20 else "Other districts"].extend(sample)
    print("| Language | District | Clips | Gama WER | Automatic WER | Shruti with pair WER |")
    print("|---|---|---:|---:|---:|---:|")
    for (lang, district), sample in sorted(groups.items()):
        rates = [np.mean([s[i]["wer"] for s in sample]) * 100 for i in range(3)]
        name = "Tamil" if lang == "ta" else "Malayalam"
        print(
            f"| {name} | {district} | {len(sample)} | "
            + " | ".join(f"{v:.2f}%" for v in rates)
            + " |"
        )


def timing(label):
    print("\n## Single-stream timing in milliseconds\n")
    print("| Mode | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    expected = {r["sha"] for r in panel() if r["split"] == "eval" and int(r["id"][-3:]) < 10}
    checks = []
    for engine, name in (("auto", "Gama"), ("smart", "Automatic")):
        data = read(engine + label + "-timing").values()
        assert {r["sha"] for r in data} == expected and len(data) == 20
        values = [
            v
            for k in ("first_ms", "stable_ms", "tail_ms")
            for v in np.percentile([r[k] for r in data], [50, 95])
        ]
        print("| " + name + " | " + " | ".join(f"{v:.1f}" for v in values) + " |")
        ref = {r["sha"]: r for r in panel()}
        checks.append(np.mean([score(ref[p["sha"]], p["text"])["wer"] for p in data]) * 100)
    print(
        f"\nThe 20 timing clips overlap the initial panel. WER in this single-stream "
        f"subset was {checks[0]:.2f}% for Gama and {checks[1]:.2f}% for automatic review."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="")
    parser.add_argument("--timing-label", default="-v2")
    parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args()
    print("# Swara speaker replay results\n\nSee [method and limitations](generalization.md).")
    if not args.initial_only:
        fresh = evaluate(["confirm"], args.label)
        table(fresh, "Fresh Vaani check after freezing the rules")
        table([x for x in fresh if x[3][0]["mixed"]], "Fresh subset with annotated English")
        timing(args.timing_label)
    rows = evaluate(["eval", "extra"], args.label)
    table(rows, "Initial panel with the stricter acceptance rule replayed")
    for split, name in (("eval", "Vaani"), ("extra", "IndicVoices")):
        table([x for x in rows if x[0]["split"] == split], "Initial panel subset from " + name)
    if not args.initial_only:
        regions(rows + fresh)
