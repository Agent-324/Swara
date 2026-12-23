"""Audit English switches on fresh speakers and repeat the original 39-token diagnostic."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from code_mix import english_forms
from compare_streams import latin
from fusion_report import paired_quality
from run_speakers import run
from score_speakers import panel, read, score
from speaker_panel import ROOT, consensus, terms
from word_selection import call_spellings

# Tally exact spellings first. Report common alternative spellings separately.
VARIANTS = {"colour": "color", "okay": "ok", "maam": "mam"}


def normalized(tokens):
    out = Counter()
    for word, count in tokens.items():
        out[VARIANTS.get(word, word)] += count
    return out


def targets():
    fixed = read("shruti-fusion")
    for row, p, _, _ in paired_quality():
        refs = row["refs"]
        gold = consensus(refs) if len(refs) == 3 else terms(refs[0])
        known = latin(p["text"])
        other = latin(english_forms(fixed[row["id"]]["text"]))
        missed = (gold - known) & other
        if missed:
            yield row, missed, known


def repeat(name="word-diagnostic"):
    rows = [row for row, _, _ in targets()]
    output = ROOT / (name + ".jsonl")
    done = read(name) if output.exists() else {}
    remaining = [row for row in rows if row["id"] not in done]
    with ThreadPoolExecutor(3) as pool, output.open("a", encoding="utf8") as out:
        for p in pool.map(lambda r: run("smart", r), remaining):
            assert "before_words" in p
            print(json.dumps(p, ensure_ascii=False), file=out, flush=True)


def diagnostic(name="call-diagnostic"):
    replay = read(name)
    counts = Counter()
    for row, missing, known in targets():
        p = replay[row["id"]]
        assert row["sha"] == p["sha"]
        before = latin(p["before_words"] or p["text"])
        after = latin(p["text"])
        old = (before - known) & missing
        now = (after - known) & missing
        counts.update(
            clips=1,
            tokens=sum(missing.values()),
            found=sum(now.values()),
            selected=sum((now - old).values()),
            lost=sum((old - now).values()),
            baseline=sum(old.values()),
            ready=p["ready"] and p["pair"] == row["lang"],
        )
    assert counts["tokens"] == 39
    print("\n## Original misses\n")
    print(
        f"The {counts['tokens']} missed English tokens were spread over {counts['clips']} development "
        f"clips. We replayed those clips with three concurrent streams. With the same ready results, "
        f"the previous selector would have recovered {counts['baseline']} of those tokens. "
        f"The new selector added {counts['selected']} and lost {counts['lost']} of these for a total of "
        f"{counts['found']} recovered tokens. The matching specialist was ready on {counts['ready']} clips. "
        "These clips informed development and are excluded from the independent test."
    )


def samples(split="words"):
    data = panel()
    new = [r for r in data if r["split"] == split]
    assert len(new) == (80 if split == "calls" else 100) and len(
        {r["speaker"] for r in data}
    ) == len(data)
    assert len({r["sha"] for r in data}) == len(data)
    live = read("smart-" + split)
    assert set(live) == {r["id"] for r in new}
    for r in new:
        p = live[r["id"]]
        assert r["sha"] == p["sha"]
        if split == "calls":
            assert "spelling_changed" in p
        before = p["before_words"] or p["text"]
        after = p["text"]
        gold = terms(r["refs"][0].lower().replace("ma'am", "mam").replace("ma’am", "mam"))
        first, second = score(r, before), score(r, after)
        for counts, text in ((first, before), (second, after)):
            counts["equivalent"] = sum((normalized(latin(text)) & normalized(gold)).values())
            counts["adjusted_total"] = sum(gold.values())
            counts["latin"] = sum(latin(text).values())
        yield r, p, first, second


def group(rows, name):
    n = len(rows)
    sums = [sum((row[col] for row in rows), Counter()) for col in (2, 3)]
    a, b = sums
    print(
        f"| {name} | {n} | {a['hits']} → {b['hits']} / {b['total']} | "
        f"{a['equivalent']} → {b['equivalent']} / {b['adjusted_total']} | "
        f"{a['both']} → {b['both']} / {n} | "
        f"{100 * a['wer'] / n:.2f}% → {100 * b['wer'] / n:.2f}% | "
        f"{100 * a['cer'] / n:.2f}% → {100 * b['cer'] / n:.2f}% |"
    )


def accuracy():
    rows = list(samples("calls"))
    print("# Swara · English word selection\n")
    print(
        f"We held out {len(rows)} speaker IDs from the second Tamil and Malayalam validation shards "
        f"of [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). "
        f"There were {len({r['district'] for r, *_ in rows})} district labels, "
        f"{sum(r['scenario'] == 'Conversation' for r, *_ in rows)} conversation clips and "
        f"{sum(r['scenario'] == 'Extempore' for r, *_ in rows)} extempore clips. "
        "No speaker ID or decoded audio hash overlapped the earlier panel. Pretraining exposure "
        "is unknown. District is an imperfect proxy for accent.\n"
    )
    print("## Previous fusion → word selection and streaming spellings\n")
    print(
        "| Group | Clips | Exact English | Spelling adjusted | Both scripts | Word error | Character error |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    group(rows, "All")
    for lang, name in (("ta", "Tamil"), ("ml", "Malayalam")):
        group([row for row in rows if row[0]["lang"] == lang], name)
    edits = [row for row in rows if row[1]["before_words"]]
    spelling_only = [p for _, p, _, _ in edits if call_spellings(p["before_words"]) == p["text"]]
    print(
        f"\nThe candidate was ready on {sum(p['ready'] for _, p, *_ in rows)} clips. "
        f"The new selector changed {len(edits)} captions. English hits rose on "
        f"{sum(b['hits'] > a['hits'] for _, _, a, b in edits)} and fell on "
        f"{sum(b['hits'] < a['hits'] for _, _, a, b in edits)}. "
        f"Total Latin-script tokens changed from {sum(a['latin'] for _, _, a, b in rows)} to "
        f"{sum(b['latin'] for _, _, a, b in rows)}. An untagged Latin token might be a proper name, "
        "a spelling variant, or a false switch.\n"
    )
    print(
        f"Exact streaming spelling substitutions explain {len(spelling_only)} of the "
        f"{len(edits)} changed captions. The panel is small and the observed difference is "
        "insufficient to claim broader vocabulary recognition.\n"
    )
    print(
        "Four concurrent streams supplied the same paced audio and reviewer result to each decision. "
        "The previous reading was captured immediately before word selection. English hits count case-insensitive "
        "matches to annotated words, with repetitions. The spelling-adjusted column treats colour/color, "
        "OK/okay and mam/ma’am as equivalent for scoring only. Both scripts means that the expected "
        "Indian script and Latin letters appeared. [Error scoring](generalization.md) uses the same "
        "per-recording rules as the earlier panel."
    )

    print("\n## Initial experiment\n")
    print(
        "The first selector used the two transcripts and repeated Gama drafts. It changed no "
        "captions on 100 separate speakers. These clips subsequently informed the streaming spelling "
        "changes, so the comparison above excludes them. The spelling changes use exact full words "
        "in live drafts and finals and can work even if the Shruti result is unavailable."
    )


def opportunity():
    fixed = read("shruti-calls")
    counts = Counter()
    for row, p, _, _ in samples("calls"):
        alt = fixed[row["id"]]
        assert alt["sha"] == row["sha"]
        gold = terms(row["refs"][0])
        missed = gold - latin(p["text"])
        candidates = missed & latin(english_forms(alt["text"]))
        recoverable = sum(candidates.values())
        counts.update(missing=sum(missed.values()), standalone=recoverable)
        if p["ready"] and p["pair"] == row["lang"]:
            counts["ready"] += recoverable
    print("\n## Remaining gaps on the independent test\n")
    print(
        f"Of {counts['missing']} exact misses, {counts['standalone']} appeared in a separate "
        "Shruti run with the full clip and correct language pair supplied. "
        f"{counts['ready']} of those tokens occurred on clips where the matching pack finished in time. "
        "These counts estimate where selection could help. A full recording can produce a different "
        "hypothesis than the audio available during a pause."
    )


def timing():
    print("\n## Latency in milliseconds\n")
    print("| Build | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    expected = {r["sha"] for r in panel() if r["split"] == "eval" and int(r["id"][-3:]) < 10}
    for name in ("before", "after", "call"):
        data = read(f"smart-{name}words-timing").values()
        assert len(data) == 20 and {p["sha"] for p in data} == expected
        values = [
            v
            for k in ("first_ms", "stable_ms", "tail_ms")
            for v in np.percentile([p[k] for p in data], [50, 95])
        ]
        print(
            "| "
            + {
                "before": "Previous fusion",
                "after": "Selector only",
                "call": "With streaming spelling",
            }[name]
            + " | "
            + " | ".join(f"{v:.1f}" for v in values)
            + " |"
        )
    print(
        "\nA single local WebSocket replayed the same 20 earlier clips in each build, previous build first. "
        "One run per mode is sensitive to scheduling. Final delay includes 320 ms of endpoint silence "
        "and packet alignment. The measurements exclude the microphone, browser rendering and WebRTC."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--replay-calls", action="store_true")
    args = parser.parse_args()
    if args.replay_calls:
        repeat("call-diagnostic")
    elif args.replay:
        repeat()
    else:
        accuracy()
        diagnostic()
        opportunity()
        timing()
