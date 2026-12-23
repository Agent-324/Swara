"""Aggregate the independent Shruti-primary replay and the prior 37-token diagnostic."""

from collections import Counter

import numpy as np

from code_mix import english_forms
from compare_streams import latin
from score_speakers import panel, read, score
from speaker_panel import terms
from word_report import normalized


def read_pairs(split):
    rows = [r for r in panel() if r["split"] == split]
    old, new = read("smart-" + split), read("primary-" + split)
    assert {r["id"] for r in rows} == old.keys() == new.keys()
    for r in rows:
        a, b = old[r["id"]], new[r["id"]]
        assert r["sha"] == a["sha"] == b["sha"]
        assert b["source"] == ("shruti" if b["decision"] == "shruti" else "gama")
        assert not b["skipped_tail"] or b["source"] == "shruti"
        yield r, a, b


def group(rows, name):
    results = []
    for col in (1, 2):
        total = Counter()
        for entry in rows:
            r, p = entry[0], entry[col]
            total.update(score(r, p["text"]))
            gold = terms(r["refs"][0].lower().replace("ma'am", "mam").replace("ma’am", "mam"))
            total["adjusted"] += sum((normalized(gold) & normalized(latin(p["text"]))).values())
            total["adjusted_total"] += sum(gold.values())
        results.append(total)
    a, b = results
    n = len(rows)

    def change(key, denom):
        return f"{a[key]} → {b[key]} / {b[denom]}"

    print(
        f"| {name} | {n} | {change('hits', 'total')} | {change('adjusted', 'adjusted_total')} | "
        f"{change('both', 'mixed')} | {100 * a['wer'] / n:.2f}% → {100 * b['wer'] / n:.2f}% | "
        f"{100 * a['cer'] / n:.2f}% → {100 * b['cer'] / n:.2f}% |"
    )


def movement(rows):
    results = Counter()
    for r, a, b in rows:
        gold = terms(r["refs"][0])
        old, new = gold & latin(a["text"]), gold & latin(b["text"])
        results.update(gained=sum((new - old).values()), lost=sum((old - new).values()))
    return results


def quality():
    data = panel()
    assert len({r["speaker"] for r in data}) == len({r["sha"] for r in data}) == len(data)
    rows = list(read_pairs("primary"))
    assert len(rows) == 100
    print("# Shruti finals with Gama drafts\n")
    print(
        "Choose **Shruti · Gama drafts · local** for the specialist-first policy. "
        "For mixed calls we kept Gama with automatic fusion as the default. In this run, "
        "Shruti lowered word error in both languages but lost English matches in Malayalam. "
        "First text arrived at the same median time. A final could change the opening, "
        "which delayed first-word stability even though median completion improved.\n"
    )
    print(
        f"The independent test used 100 previously unused [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) "
        f"validation speaker IDs across {len({r['district'] for r, _, _ in rows})} district labels. "
        f"{sum(r['scenario'] == 'Conversation' for r, _, _ in rows)} clips were conversation and "
        f"{sum(r['scenario'] == 'Extempore' for r, _, _ in rows)} were extempore speech. "
        "No speaker IDs or decoded audio hashes overlap prior panels. Pretraining exposure is unknown. "
        "We sampled clips with English annotations, including names and loanwords. District metadata is a proxy for regional diversity.\n"
    )
    print("## Previous automatic fusion → Shruti primary\n")
    print(
        "| Group | Clips | English matches | Spelling adjusted | Both scripts | Word error | Character error |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    group(rows, "All")
    for code, name in (("ta", "Tamil"), ("ml", "Malayalam")):
        group([x for x in rows if x[0]["lang"] == code], name)
    for scenario in ("Conversation", "Extempore"):
        group([x for x in rows if x[0]["scenario"] == scenario], scenario)
    m = movement(rows)
    changes = np.array(
        [100 * (score(r, b["text"])["wer"] - score(r, a["text"])["wer"]) for r, a, b in rows]
    )
    lo, hi = np.percentile(
        np.random.default_rng(796).choice(changes, (10000, len(rows))).mean(axis=1), [2.5, 97.5]
    )
    print(
        f"\nWe gained {m['gained']} English matches and lost {m['lost']}. Word error fell on "
        f"{sum(changes < 0)} clips, rose on {sum(changes > 0)} and was unchanged on {sum(changes == 0)}. "
        f"The paired mean change was {changes.mean():+.2f} percentage points "
        f"(95% paired bootstrap interval {lo:+.2f} to {hi:+.2f}).\n"
    )
    reasons = Counter(b["decision"] for _, _, b in rows)
    print(
        f"Shruti supplied {reasons['shruti']} finals, with {sum(b['skipped_tail'] for _, _, b in rows)} "
        f"bypassing Gama's final decoding step. Fallback counts were "
        + ", ".join(f"{key} {v}" for key, v in sorted(reasons.items()) if key != "shruti")
        + ".\n"
    )
    print(
        f"Two separate replays used identical ordered audio and four concurrent streams. The shared CPU worker "
        f"returned a candidate in time on {sum(a['ready'] for _, a, _ in rows)} previous and "
        f"{sum(b['ready'] for _, _, b in rows)} new clips. Availability can vary between runs. "
        "The primary route used no reference labels. English matches count repeated words and ignore case and order. "
        "Spelling adjustment equates colour/color, OK/okay and mam/ma’am. Both scripts counts clips containing "
        "both Latin letters and the expected Indian script. [Error scoring and setup](generalization.md)."
    )


def diagnostic():
    rows = list(read_pairs("calls"))
    fixed = read("shruti-calls")
    total = got = other = 0
    for r, a, b in rows:
        p = fixed[r["id"]]
        assert r["sha"] == p["sha"]
        old = latin(a["text"])
        missed = terms(r["refs"][0]) - old
        targets = missed & latin(english_forms(p["text"]))
        recovered = missed & (latin(b["text"]) - old)
        total += sum(targets.values())
        got += sum((targets & recovered).values())
        other += sum((recovered - targets).values())
    assert total == 37
    m = movement(rows)
    print("\n## Previous misses\n")
    print(
        f"On the earlier 80 clips, Shruti primary recovered {got} of the 37 original missed tokens "
        f"identified by the correct-pair offline replay. It also gained {other} other matches and "
        f"lost {m['lost']} existing matches. The previous replay used four concurrent streams and this "
        "diagnostic used three. This is development data, excluded from the fresh comparison."
    )


def timing():
    expected = {r["sha"] for r in panel() if r["split"] == "eval" and int(r["id"][-3:]) < 10}
    print("\n## Single live stream in milliseconds\n")
    print("| Mode | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, tag in (
        ("Fusion", "smart-beforeprimary-timing"),
        ("Shruti primary", "primary-timing"),
    ):
        records = read(tag).values()
        assert len(records) == 20 and {p["sha"] for p in records} == expected
        values = [
            v
            for key in ("first_ms", "stable_ms", "tail_ms")
            for v in np.percentile([p[key] for p in records], [50, 95])
        ]
        print("| " + label + " | " + " | ".join(f"{v:.1f}" for v in values) + " |")
    print(
        f"\nShruti supplied {sum(p['source'] == 'shruti' for p in records)} of the 20 new finals. "
        "The two builds replayed the same earlier clips once each at speech speed with 80 ms packets. "
        "First text and first stable word are measured from clip start. Stability refers to the time when "
        "the first normalized word stops changing, regardless of correctness. Final delay is measured after "
        "clip end and includes the 320 ms quiet window. Network transport and browser rendering are excluded."
    )


if __name__ == "__main__":
    quality()
    diagnostic()
    timing()
