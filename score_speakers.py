"""Compare local hypotheses against all annotators. No audio leaves the machine."""

import json
import re
from collections import Counter
from functools import lru_cache
from statistics import median

from benchmark import errors, normalize, words
from code_mix import written_languages
from compare_streams import latin
from speaker_panel import ROOT, consensus, terms

TAG = re.compile(r"\{([^{}]+)\}")


def versions(ref):
    clean = re.sub(r"<[^>]+>", " ", ref)
    native = TAG.sub("", clean)
    # Support a single word followed by a translation, or adjacent grouped tags.
    tokens = []
    pending = []

    def flush():
        if pending:
            converted = " ".join(pending).replace("-", " ").split()
            if converted:
                del tokens[max(0, len(tokens) - len(converted)) :]
                tokens.extend(converted)
            pending.clear()

    for piece in re.findall(r"\{[^{}]+\}|[^\s{}]+", clean):
        if piece.startswith("{"):
            pending.append(piece[1:-1])
        else:
            flush()
            if normalize(piece):
                tokens.append(piece)
    flush()
    return (native, " ".join(tokens))


def panel():
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))


def read(name):
    result = {}
    for line in (ROOT / (name + ".jsonl")).read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        result[r["id"]] = r
    return result


@lru_cache(maxsize=4096)
def stats(text, lang, refs):
    english = consensus(refs) if len(refs) == 3 else terms(refs[0])
    scripts = set(written_languages(text))
    char = normalize(text)
    word = words(text)
    c = w = 0
    for ref in refs:
        forms = versions(ref)
        c += min(errors(normalize(f), char) / max(len(normalize(f)), 1) for f in forms)
        w += min(errors(words(f), word) / max(len(words(f)), 1) for f in forms)
    return Counter(
        n=1,
        cer=c / len(refs),
        wer=w / len(refs),
        target=lang in scripts,
        other=bool(scripts - {"en", lang}),
        mixed=bool(english),
        both=bool(english and {lang, "en"} <= scripts),
        hits=sum((english & latin(text)).values()),
        total=sum(english.values()),
    )


def score(row, text):
    refs = tuple(row["refs"])
    if row.get("split") == "extra":
        # IndicVoices also brackets non-speech events. Keep the sampling fixed.
        refs = tuple(re.sub(r"\{(?:ugh|tsk)\}", " ", ref, flags=re.IGNORECASE) for ref in refs)
    return stats(text, row["lang"], refs)


def summarize(data, hypothesis):
    result = Counter()
    for r in data:
        result.update(score(r, hypothesis(r)))
    n = result["n"]
    return (
        f"n={n} CER {100 * result['cer'] / n:.2f} WER {100 * result['wer'] / n:.2f} "
        f"English {result['hits']}/{result['total']} both {result['both']}/{result['mixed']} "
        f"target {result['target']} other {result['other']}"
    )


if __name__ == "__main__":
    import sys

    names = sys.argv[2:] or ["auto", "shruti"]
    for name in names:
        preds = read(name)
        sample = [r for r in panel() if r["split"] == sys.argv[1]]
        assert all(preds[r["id"]]["sha"] == r["sha"] for r in sample)
        for lang in ["ta", "ml", "all"]:
            print(
                name,
                lang,
                summarize(
                    [r for r in sample if lang in ("all", r["lang"])],
                    lambda r, results=preds: results[r["id"]]["text"],
                ),
            )
        if name == "shruti":
            print("median CPU ms", median(preds[r["id"]]["compute_ms"] for r in sample))
