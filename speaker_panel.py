"""Build a speaker-disjoint Swara panel locally from Vaani Benchmark 1.0."""

import argparse
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(".asr-panel/voices")


def terms(line):
    return Counter(
        w.lower()
        for a in re.findall(r"\{([^}]+)\}", line)
        for w in re.findall(r"[A-Za-z]+", a)
        if len(w) > 1
    )


def consensus(refs):
    a, b, c = map(terms, refs)
    return (a & b) | (a & c) | (b & c)


def build(folder, confirm=False, fusion=False):
    import duckdb
    import soundfile as sf

    db = duckdb.connect(config={"threads": 2, "memory_limit": "512MB"})
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5199 if fusion else 5198 if confirm else 5197)
    manifest = ROOT / "manifest.json"
    prior = json.loads(manifest.read_text(encoding="utf8")) if confirm or fusion else []
    prior = [r for r in prior if r["split"] != ("fusion" if fusion else "confirm")]
    reserved = {r["speaker"] for r in prior}
    splits = [("confirm", 75)] if confirm else [("eval", 100), ("dev", 20)]
    if fusion:
        splits = [("fusion", 30)]
    clips = []
    for lang, name in (("ta", "tamil"), ("ml", "malayalam")):
        path = next((folder / "data" / name).glob("test*.parquet"))
        ds = db.read_parquet(str(path))
        rows = ds.select(
            "speakerID,district,gender,duration,transcription_v1,transcription_v2,"
            "transcription_v3,audio.path"
        ).fetchall()
        rng.shuffle(rows)
        buckets = defaultdict(list)
        for sid, district, gender, duration, *labels, filename in rows:
            if 1.4 <= duration <= 10 and all(labels):
                buckets[district].append((sid, filename, gender, labels, bool(consensus(labels))))
        selected = {}
        for split, count in splits:
            counts = Counter()
            for i in range(count):
                mixed = i % 5 != 4
                pool = sorted(buckets, key=lambda d: (counts[d], d))
                available = [
                    (d, entry) for d in pool for entry in buckets[d] if entry[0] not in reserved
                ]
                d, (sid, fn, gender, refs, _) = min(
                    available, key=lambda pair: (pair[1][-1] != mixed, counts[pair[0]])
                )
                reserved.add(sid)
                counts[d] += 1
                selected[fn] = {
                    "id": f"{split}-{lang}-{i:03}",
                    "lang": lang,
                    "split": split,
                    "speaker": sid,
                    "district": d,
                    "gender": gender,
                    "refs": refs,
                }
            print(split, lang, counts)
        for (item,) in ds.select("audio").fetchall():
            if item["path"] not in selected:
                continue
            row = selected.pop(item["path"])
            samples, rate = sf.read(io.BytesIO(item["bytes"]), dtype="int16")
            assert rate == 16000 and samples.ndim == 1
            row["seconds"] = len(samples) / rate
            row["sha"] = hashlib.sha256(samples.tobytes()).hexdigest()
            sf.write(ROOT / (row["id"] + ".wav"), samples, rate, subtype="PCM_16")
            clips.append(row)
        assert not selected
    assert len({x["speaker"] for x in clips}) == len(clips) == 2 * sum(n for _, n in splits)
    assert len({x["sha"] for x in prior + clips}) == len(prior) + len(clips)
    rng.shuffle(clips)
    clips.sort(key=lambda r: r["split"])
    manifest.write_text(json.dumps(prior + clips, ensure_ascii=False), encoding="utf8")
    print(
        "seconds",
        round(sum(r["seconds"] for r in clips)),
        "with English",
        sum(bool(consensus(r["refs"])) for r in clips),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fusion", action="store_true", help="Append 60 more held-out speakers")
    modes.add_argument(
        "--confirm",
        action="store_true",
        help="Append a fresh Vaani test excluding all previous speaker IDs",
    )
    args = parser.parse_args()
    build(args.folder, args.confirm, args.fusion)
