"""Report paired caption quality and latency without exposing recordings or text."""

from collections import Counter
from time import perf_counter_ns

import numpy as np

from automatic_review import accept, combine
from code_mix import english_forms
from compare_streams import latin
from score_speakers import panel, read, score
from speaker_panel import consensus, terms


def paired_quality():
    data = panel()
    samples = [r for r in data if r["split"] == "fusion"]
    prior = [r for r in data if r["split"] != "fusion"]
    assert len(samples) == 100 and len({r["speaker"] for r in samples}) == len(samples)
    for key in ("speaker", "sha"):
        assert not {r[key] for r in samples} & {r[key] for r in prior}
    results = read("smart-fusion")
    assert {r["id"] for r in samples} == results.keys()
    rows = []
    for row in samples:
        p = results[row["id"]]
        assert p["sha"] == row["sha"]
        old = p["original"] if p["fused"] else p["text"]
        if p["fused"]:
            assert p["reviewed"] and p["ready"] and accept(old, p["text"], p["pair"])
        rows.append((row, p, score(row, old), score(row, p["text"])))
    return rows


def summarize(rows, name):
    n = len(rows)
    counts = []
    for col in (2, 3):
        total = Counter()
        for row in rows:
            total.update(row[col])
        counts.append(total)
    old, new = counts
    rates = [f"{old[k] * 100 / n:.2f}% → {new[k] * 100 / n:.2f}%" for k in ("wer", "cer")]
    english = f"{old['hits']} → {new['hits']} / {new['total']}"
    mixed = f"{old['both']} → {new['both']} / {new['mixed']}"
    print(f"| {name} | {n} | {rates[0]} | {rates[1]} | {english} | {mixed} |")


def missed_switches(rows):
    """Diagnostic only. Reference language and complete recordings stay out of live routing."""
    fixed = read("shruti-fusion")
    missing = Counter()
    for row, p, _, _ in rows:
        result = fixed[row["id"]]
        assert result["sha"] == row["sha"]
        refs = row["refs"]
        gold = consensus(refs) if len(refs) == 3 else terms(refs[0])
        missed = gold - latin(p["text"])
        supplied = latin(english_forms(result["text"]))
        available = sum((missed & supplied).values())
        missing["total"] += sum(missed.values())
        missing["offline"] += available
        if p["ready"] and p["pair"] == row["lang"]:
            missing["ready"] += available
    print("\n## English words still missing\n")
    print(
        f"Of {missing['total']} missed English tokens, {missing['offline']} appeared in a separate "
        f"full-audio Shruti replay supplied with the correct pair. Of those, {missing['ready']} "
        "occurred on clips where the matching live reviewer was ready. These are potential candidates, "
        "not guaranteed recoveries. The offline replay can differ from the live hypothesis. Exact matches "
        "also penalize spelling variants, inflections and words written in the local script."
    )


def profile_merge(rows):
    """Measure CPU work only, without model inference or WebSocket scheduling."""
    fixed = read("shruti-fusion")
    pairs = [
        (
            p["original"] if p["reviewed"] else p["text"],
            english_forms(fixed[row["id"]]["text"]),
            p["pair"],
        )
        for row, p, _, _ in rows
        if p["ready"] and p["pair"] == row["lang"]
    ]
    samples = {accept: [], combine: []}
    for i in range(50):
        for args in pairs:
            for fn in (accept, combine) if i % 2 == 0 else (combine, accept):
                start = perf_counter_ns()
                fn(*args)
                samples[fn].append((perf_counter_ns() - start) / 1e6)
    print(
        f"\n## CPU text processing alone\n\nThe comparison used {len(pairs)} pairs of text "
        "from the live Gama captions and offline Shruti check, 50 repetitions per pair. "
        "It excludes speech recognition, scheduling of the GPU work and network transport.\n"
    )
    for fn, name in ((accept, "Whole-caption check"), (combine, "Check including partial merge")):
        p50, p95 = np.percentile(samples[fn], [50, 95])
        print(f"- {name} took {p50:.3f} ms at the median and {p95:.3f} ms at p95.")


def timing():
    print("\n## Single-stream timing\n")
    print(
        "| Automatic review | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    expected = {
        r["id"]: r["sha"] for r in panel() if r["split"] == "eval" and int(r["id"][-3:]) < 10
    }
    for label, name in (("premerge", "Previous"), ("postmerge", "Combined")):
        data = read(f"smart-{label}-timing")
        assert {k: p["sha"] for k, p in data.items()} == expected and len(data) == 20
        values = [
            v
            for k in ("first_ms", "stable_ms", "tail_ms")
            for v in np.percentile([p[k] for p in data.values()], [50, 95])
        ]
        print("| " + name + " | " + " | ".join(f"{v:.1f}" for v in values) + " |")
    print(
        "\nAll times are milliseconds. Both runs used the same 20 earlier recordings in the same order "
        "with live packet pacing. The previous build ran first. Each mode ran once. First and stable "
        "are measured from clip start. Final delay includes four 80 ms quiet frames after the audio. "
        "The replay excludes browser rendering, WebRTC and the optional early drafts and speech filter."
    )


def report(rows):
    print("# Combining Gama and Shruti in Swara\n")
    print(
        f"The panel contains {len(rows)} new speaker IDs across {len({r['district'] for r, *_ in rows})} district labels. "
        "It includes 60 Vaani and 40 IndicVoices clips. Districts describe recording coverage and do not establish accents. "
        "All 30 Malayalam clips from Vaani in this panel are from Kollam. The remaining Malayalam clips come from IndicVoices.\n"
    )
    print("## Previous automatic review → combined captions\n")
    print("| Group | Clips | Word error | Character error | English matches | Both scripts |")
    print("|---|---:|---:|---:|---:|---:|")
    summarize(rows, "All")
    for lang, name in (("ta", "Tamil"), ("ml", "Malayalam")):
        summarize([row for row in rows if row[0]["lang"] == lang], name)
    summarize([row for row in rows if row[2]["mixed"]], "With English annotations")
    for count, name in ((3, "Vaani"), (1, "IndicVoices")):
        summarize([row for row in rows if len(row[0]["refs"]) == count], name)
    delta = np.array([100 * (b["wer"] - a["wer"]) for _, _, a, b in rows])
    ci = np.percentile(
        np.random.default_rng(789).choice(delta, (10000, len(rows))).mean(axis=1), [2.5, 97.5]
    )
    print(
        f"\nWER changed by {delta.mean():+.2f} percentage points. The paired 95% bootstrap interval "
        f"was {ci[0]:+.2f} to {ci[1]:+.2f} points. WER fell on {sum(delta < 0)} clips, rose on "
        f"{sum(delta > 0)} and was unchanged on {sum(delta == 0)}.\n"
    )
    live = [p for _, p, _, _ in rows]
    used = sum(p["fused"] for p in live)
    print(
        f"Of {sum(p['ready'] for p in live)} ready suggestions, {sum(p['reviewed'] for p in live) - used} "
        f"passed the original whole-caption test and {used} more contributed parts of the caption.\n"
    )
    print(
        "The quality replay ran four concurrent local streams. Each comparison uses the same recognizer "
        "outputs and the same deadline. Where a partial merge ran, the previous policy would have kept the "
        "original Gama line. Everywhere else both policies used the same result. This isolates the merge "
        "decision from CPU availability. English annotations include loanwords and names. Matching both scripts "
        "does not imply the correct words. See [scoring and data sources](generalization.md)."
    )


if __name__ == "__main__":
    samples = paired_quality()
    report(samples)
    missed_switches(samples)
    timing()
    profile_merge(samples)
