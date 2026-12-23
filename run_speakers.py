"""Replay a frozen local manifest, saving predictions under the ignored panel folder."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from compare_streams import audio, gama, metrics
from speaker_panel import ROOT


def run(engine, item):
    x = audio(ROOT / (item["id"] + ".wav"))
    pcm = (x * 32768).astype("<i2").tobytes()
    if hashlib.sha256(pcm).hexdigest() != item["sha"]:
        raise ValueError("Recording differs from the manifest for " + item["id"])
    start = perf_counter()
    if engine == "shruti":
        import shruti_review

        text = shruti_review.recognize(x, item["lang"])
        if text is None:
            raise RuntimeError("Shruti pack unavailable")
        result = {"text": text, "compute_ms": round((perf_counter() - start) * 1000)}
    else:
        info = {}
        events, verified = gama(
            x,
            item["lang"] if engine == "pair" else "auto",
            metadata=info,
            smart=engine == "smart",
            primary=engine == "primary",
        )
        m = metrics(events, "", len(x) / 16000)
        result = {k: m[k] for k in ("text", "first_ms", "stable_ms", "tail_ms")}
        if (
            engine == "primary"
            and item["split"] in ("stable", "verify")
            and "before_stable" not in info
        ):
            raise RuntimeError("Restart the updated ASR worker before recording stability data")
        result.update(info, verified=verified)
    return dict(id=item["id"], sha=item["sha"], **result)


def paired_timing(data, label):
    """Alternate which mode goes first and time just one stream at once."""
    engines = ("auto", "smart")
    files = {key: ROOT / (key + label + "-timing.jsonl") for key in engines}
    if any(p.exists() for p in files.values()):
        raise FileExistsError("Use a fresh --label to avoid mixing timing sessions")
    for i, item in enumerate(data):
        for key in engines if i % 2 == 0 else reversed(engines):
            result = run(key, item)
            with files[key].open("a", encoding="utf8") as out:
                print(json.dumps(result, ensure_ascii=False), file=out)
        print(i + 1, "of", len(data), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["auto", "pair", "shruti", "smart", "primary", "compare"])
    parser.add_argument("--jobs", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fresh", action="store_const", dest="split", const="primary")
    group.add_argument("--stable", action="store_const", dest="split", const="stable")
    group.add_argument("--verify", action="store_const", dest="split", const="verify")
    group.add_argument("--ml-check", action="store_const", dest="split", const="ml-check")
    for split in ("timing", "extra", "eval", "confirm", "fusion", "words", "calls"):
        group.add_argument("--" + split, action="store_const", dest="split", const=split)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.engine == "compare" and args.split != "timing":
        parser.error("compare needs --timing")
    if (args.engine == "shruti" or args.split == "timing") and args.jobs != 1:
        parser.error("Use one request at a time for timing or standalone Shruti")
    data = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    if args.split == "timing":
        data = [r for r in data if r["split"] == "eval" and int(r["id"][-3:]) < 10]
        if args.engine == "compare":
            return paired_timing(data, args.label)
    elif args.split == "ml-check":
        data = [r for r in data if r["split"] == "primary" and r["lang"] == "ml"]
    elif args.split:
        data = [r for r in data if r["split"] == args.split]
    else:
        data = [r for r in data if r["split"] in ("dev", "eval")]
    suffix = "-" + args.split if args.split and args.split != "eval" else ""
    path = ROOT / (args.engine + args.label + suffix + ".jsonl")
    done = (
        {json.loads(s)["sha"] for s in path.read_text(encoding="utf8").splitlines()}
        if path.exists()
        else set()
    )
    with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(args.jobs) as pool:
        remaining = [x for x in data if x["sha"] not in done]
        for i, r in enumerate(pool.map(lambda item: run(args.engine, item), remaining), 1):
            print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
            if i % 20 == 0:
                print(args.engine, i, "of", len(remaining), flush=True)


if __name__ == "__main__":
    main()
