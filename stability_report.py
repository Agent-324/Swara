"""Aggregate paired caption changes, keeping speaker information and transcripts local."""

from collections import Counter
from statistics import median

import numpy as np

from benchmark import words
from compare_streams import latin
from primary_report import movement, read_pairs
from score_speakers import panel, read, score, versions
from speaker_panel import terms


def previous(p):
    return p["before_stable"] if p["before_stable"] is not None else p["text"]


def stats(rows, name, getter):
    totals = Counter()
    for r, old, new in rows:
        text = getter(old, new)
        totals.update(score(r, text))
        totals["latin"] += sum(latin(text).values())
    n = len(rows)
    print(
        f"| {name} | {totals['hits']}/{totals['total']} | {totals['latin']} | "
        f"{totals['both']}/{totals['mixed']} | {totals['wer'] * 100 / n:.2f}% | "
        f"{totals['cer'] * 100 / n:.2f}% |"
    )


def header():
    print("| Reading | English hits | Latin tokens | Both scripts | Word error | Character error |")
    print("|---|---:|---:|---:|---:|---:|")


def compare(rows, title):
    print(f"\n## {title}\n")
    header()
    stats(rows, "Gama fusion", lambda a, b: a["text"])
    stats(rows, "Shruti primary", lambda a, b: previous(b))
    stats(rows, "With stability checks", lambda a, b: b["text"])
    paired = [(r, {"text": previous(b)}, b) for r, a, b in rows]
    m = movement(paired)
    changed = sum(prev["text"] != p["text"] for r, prev, p in paired)
    extra = sum(
        sum(
            (
                (latin(p["text"]) - latin(prev["text"]))
                - (terms(r["refs"][0]) - latin(prev["text"]))
            ).values()
        )
        for r, prev, p in paired
    )
    print(
        f"\nThe checks changed {changed} of {len(rows)} captions. For tagged English words, "
        f"they gained {m['gained']} and lost {m['lost']}. "
        f"The number of extra Latin tokens without a matching reference tag was {extra}."
    )


def stability(rows):
    paired = [
        (b["old_stable_ms"], b["stable_ms"])
        for _, _, b in rows
        if b["old_stable_ms"] is not None and b["stable_ms"] is not None
    ]
    correct = [0, 0]
    for r, _, b in rows:
        for i, text in enumerate((previous(b), b["text"])):
            opening = words(text)[:1]
            correct[i] += int(
                bool(opening) and any(opening == words(form)[:1] for form in versions(r["refs"][0]))
            )
    print("\n## First-word stability on the new clips\n")
    print(
        f"Among {len(paired)} nonempty pairs, the first word stopped changing at a median of "
        f"{median(x for x, y in paired):g} ms before the checks and {median(y for x, y in paired):g} ms after. "
        f"It stabilized earlier on {sum(y < x for x, y in paired)} clips and later on {sum(y > x for x, y in paired)}. "
        f"The first word matched the reference on {correct[0]} of {len(rows)} clips before "
        f"and {correct[1]} after. "
        "These comparisons use the same timestamped drafts and final arrival for both readings."
    )


def accuracy():
    data = panel()
    assert len(data) == len({r["sha"] for r in data}) == len({r["speaker"] for r in data})
    rows = list(read_pairs("verify"))
    assert len(rows) == 80
    print("# Malayalam switches and first-word stability\n")
    print(
        "The revision made a small improvement in Malayalam English-word recall and left Tamil "
        "word error unchanged. Gama fusion had the lowest overall word error on these speakers. "
        "The new Shruti mode remains selectable. The results do not establish a broad advantage "
        "for either model across accents.\n"
    )
    print(
        f"The new panel contains 80 previously unused speaker IDs across {len({r['district'] for r, _, _ in rows})} "
        "district labels in [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). "
        f"It includes {sum(r['scenario'] == 'Conversation' for r, _, _ in rows)} conversation clips and "
        f"{sum(r['scenario'] == 'Extempore' for r, _, _ in rows)} extempore clips. "
        "The first training shard per language provided new speakers after the available validation pool "
        "ran low. No IDs or audio hashes overlap prior Swara panels. Model training overlap is unknown. "
        "No models were trained or fine-tuned in this experiment.\n"
    )
    print(
        "Both engines received the same audio in separate four-stream replays. For the paired Shruti "
        "comparison the worker also recorded what the unmodified primary decoder would have displayed "
        "with the identical drafts, language decision and deadline. No reference text entered inference. "
        "English hits count tagged words in Latin script, including repeated words and names. Both scripts "
        "means that the expected native script and Latin text both appear. [Scoring and setup](generalization.md)."
    )
    compare(rows, "All 80 clips")
    for lang, name in (("ml", "Malayalam"), ("ta", "Tamil")):
        compare([x for x in rows if x[0]["lang"] == lang], name + " with English")
    stability(rows)
    print(
        f"\nShruti finalized {sum(b['source'] == 'shruti' for _, _, b in rows)} clips and "
        f"Gama covered {sum(b['source'] == 'gama' for _, _, b in rows)}. "
        "Network transport, browser rendering and overlapping callers were excluded."
    )


def timing():
    print("\n## Single-call latency in milliseconds\n")
    print("| Build | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    expected = {r["sha"] for r in panel() if r["split"] == "eval" and int(r["id"][-3:]) < 10}
    for label, mode in (("Before", "before"), ("After", "final")):
        data = read("primary-" + mode + "stable-timing").values()
        assert len(data) == 20 and {p["sha"] for p in data} == expected
        values = [
            v
            for key in ("first_ms", "stable_ms", "tail_ms")
            for v in np.percentile([p[key] for p in data], [50, 95])
        ]
        print("| " + label + " | " + " | ".join(f"{v:.1f}" for v in values) + " |")
    print(
        "\nOne serial replay per build on the same 20 earlier Vaani clips, previous build first. "
        "First text and stability are timed from clip start, final delay from clip end including "
        "four 80 ms quiet packets. P95 is sensitive to individual outliers."
    )
    print(
        "\nUsing the updated run's timestamps and swapping only the final text, the median "
        f"time to a stable first word fell from {median(p['old_stable_ms'] for p in data):g} "
        f"to {median(p['stable_ms'] for p in data):g} ms. "
        f"It improved on {sum(p['old_stable_ms'] > p['stable_ms'] for p in data)} clips "
        f"and worsened on {sum(p['old_stable_ms'] < p['stable_ms'] for p in data)}. "
        "This paired check isolates the wording change. Only the separate runs measure processing time."
    )


def regression():
    print("\n## First iteration\n")
    print(
        "On a separate 100-speaker panel the first attempt held six opening words earlier but "
        "reduced correct openings from 67 to 64. English matches were unchanged. We used those clips "
        "to narrow the opening rule and to improve Malayalam suffix handling, then froze the changes "
        "before the 80-speaker check above."
    )
    candidates = read("primary-ml-check")
    rows = [(r, a, candidates[r["id"]]) for r, a, _ in read_pairs("primary") if r["lang"] == "ml"]
    assert len(rows) == 50 and all(r["sha"] == b["sha"] for r, _, b in rows)
    compare(rows, "Earlier Malayalam development clips")
    print(
        "\nThese 50 clips informed the design and are excluded from the independent evaluation. "
        "The paired baseline can differ from the earlier published score because CPU availability varies."
    )


if __name__ == "__main__":
    accuracy()
    timing()
    regression()
