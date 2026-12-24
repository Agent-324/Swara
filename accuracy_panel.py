"""Compare Fast Auto and full-phrase local reviews on the accuracy panel."""

import json
import sys
import urllib.request as http
from statistics import median
from time import perf_counter

from compare_streams import gama
from score_speakers import summarize
from speed_panel import ACCURACY, DIR, load_audio, rows


def run(mode):
    path = DIR / (mode + ".jsonl")
    done = outputs(mode) if path.exists() else {}
    with path.open("a") as f:
        for r in rows():
            if r["id"] in done:
                continue
            x = load_audio(r, DIR)
            info = {"id": r["id"], "sha": r["sha"]}
            events, _ = gama(x, "auto", metadata=info, smart=mode == "smart")
            info.update(
                text=events[-1][1], ms=round(1000 * (events[-1][0] - len(x) / 16000))
            )
            if mode == "full":
                # Include the known pair for a separate diagnostic only.
                for code in sorted(
                    {r["lang"]} | (set(info["languages"]) & {"ta", "ml", "hi"})
                ):
                    req = http.Request(
                        "http://127.0.0.1:8765/local-review/" + code,
                        x.tobytes(),
                        {
                            "Origin": "http://127.0.0.1:8765",
                            "Content-Type": "application/octet-stream",
                        },
                    )
                    t = perf_counter()
                    with http.urlopen(req, timeout=15) as res:
                        info[code] = json.load(res)["text"]
                    info[code + "ms"] = round((perf_counter() - t) * 1000)
            print(json.dumps(info), file=f, flush=True)


def outputs(mode):
    records = list(map(json.loads, (DIR / (mode + ".jsonl")).read_text().splitlines()))
    data = {r["id"]: r for r in records}
    if len(data) != len(records):
        raise ValueError("Duplicate result")
    return data


def report():
    smart = outputs("smart")
    full = outputs("full")
    data = rows()
    for r in data:
        a = full[r["id"]]
        b = smart[r["id"]]
        if a["sha"] != r["sha"] or b["sha"] != r["sha"]:
            raise ValueError("Audio mismatch")
        codes = [x for x in a["languages"] if x != "en"]
        pair = (
            a["acoustic"]
            if a["acoustic"] in codes
            else codes[0]
            if len(codes) == 1
            else None
        )
        if not a["text"].strip():
            pair = None
        r.update(
            gama=a["text"],
            smart=b["text"],
            auto=a.get(pair) or a["text"],
            fixed=a[r["lang"]] or a["text"],
            route=pair,
            ms=a[r["lang"] + "ms"],
        )
    for lang in ("ml", "ta", "hi", "all"):
        subset = [r for r in data if lang == "all" or r["lang"] == lang]
        print(
            lang,
            "correct",
            sum(r["route"] == r["lang"] for r in subset),
            "skipped",
            sum(r["route"] is None for r in subset),
            "fixed review ms",
            median(r["ms"] for r in subset),
        )
        for k in ["gama", "smart", "auto", "fixed"]:
            print(k, summarize(subset, lambda r, key=k: r[key]))


if __name__ == "__main__":
    if not ACCURACY or sys.argv[1] not in ("smart", "full", "report"):
        raise SystemExit("Use accuracy_panel.py smart|full|report --accuracy")
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1])
