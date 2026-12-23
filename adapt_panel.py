"""Select private training, development and locked test audio from IndicVoices."""

import argparse
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

from indic_panel import annotate
from speaker_panel import ROOT, terms

WORK = ROOT.parent / "ml-switch"


def reference(text):
    text = re.sub(r"<[^>]+>", " ", text)
    ref = re.sub(r"\[([^\]]+)\]", annotate, text)
    return re.sub(r"\{(?:ugh|tsk|beep)\}", " ", ref, flags=re.IGNORECASE)


def audit(rows, prior):
    seen = {r["speaker"] for r in prior}
    hashes = {r["sha"] for r in prior}
    splits = {}
    for row in rows:
        sid = row["speaker"]
        if not sid or sid in seen or row["sha"] in hashes:
            raise ValueError("Duplicate recording or previously used speaker")
        if sid in splits and (row["split"] != "train" or splits[sid] != "train"):
            raise ValueError("Speaker overlap")
        if row["lang"] != "ml" and row["split"] != "test":
            raise ValueError("Training and development are Malayalam only")
        splits[sid] = row["split"]
        hashes.add(row["sha"])


def manifest():
    rows = json.loads((WORK / "manifest.json").read_text(encoding="utf8"))
    audit(rows, json.loads((ROOT / "manifest.json").read_text(encoding="utf8")))
    return rows


def build(folder, shards):
    import duckdb
    import soundfile as sf

    WORK.mkdir(exist_ok=True)
    if (WORK / "manifest.json").exists():
        raise FileExistsError("Do not overwrite an existing adaptation panel")
    db = duckdb.connect(config={"threads": 2, "memory_limit": "700MB"})
    prior = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    seen = {r["speaker"] for r in prior}
    rng = random.Random(19048)
    rows = []
    for lang, name in (("ta", "tamil"), ("ml", "malayalam")):
        paths = [
            next((folder / name).glob(f"train-{i:05}-*.parquet"))
            for i in ([0] if lang == "ta" else shards)
        ]
        ds = db.read_parquet([str(p) for p in paths])
        pool = []
        for sid, district, duration, text, path, scenario in ds.select(
            "speaker_id,district,duration,unsanitized_normalized,audio_filepath.path,scenario"
        ).fetchall():
            if not sid or sid in seen or not district or not 1.8 <= duration <= 8:
                continue
            if scenario not in ("Conversation", "Extempore"):
                continue
            ref = reference(text)
            if re.search("[ഀ-ൿ]" if lang == "ml" else "[஀-௿]", ref):
                pool.append(
                    {
                        "speaker": sid,
                        "district": district,
                        "refs": [ref],
                        "path": path,
                        "lang": lang,
                        "mixed": bool(terms(ref)),
                    }
                )
        rng.shuffle(pool)
        selected = {}

        def choose(
            split, count, mixed, limit=1, *, pool=pool, selected=selected, lang=lang
        ):
            counts = Counter()
            uses = Counter()
            for _ in range(count):
                best = min(
                    (
                        r
                        for r in pool
                        if r["mixed"] == mixed
                        and r["speaker"] not in seen
                        and uses[r["speaker"]] < limit
                        and r["path"] not in selected
                    ),
                    key=lambda r: (uses[r["speaker"]], counts[r["district"]]),
                    default=None,
                )
                if not best:
                    if split != "train":
                        raise ValueError("Insufficient disjoint speakers")
                    break
                counts[best["district"]] += 1
                uses[best["speaker"]] += 1
                selected[best["path"]] = dict(
                    best, split=split, id=f"{split}-{lang}-{len(selected):04}"
                )
            if split != "train":
                seen.update(uses)
            print(
                lang,
                split,
                mixed,
                sum(uses.values()),
                "clips,",
                len(uses),
                "speakers",
                flush=True,
            )

        choose("test", 40, True)
        if lang == "ml":
            choose("test", 20, False)
            choose("dev", 40, True)
            choose("dev", 15, False)
            choose("train", 120, False, limit=4)
            choose("train", 900, True, limit=6)
        if lang == "ml" and not any(
            r["split"] == "train" and r["mixed"] for r in selected.values()
        ):
            raise ValueError("No training examples")
        for (item,) in (
            ds.filter(duckdb.SQLExpression("audio_filepath.path").isin(*selected))
            .select("audio_filepath")
            .fetchall()
        ):
            row = selected.pop(item["path"])
            del row["path"]
            pcm, rate = sf.read(io.BytesIO(item["bytes"]), dtype="int16")
            if rate != 16000 or pcm.ndim != 1:
                raise ValueError("Expected mono 16 kHz recording")
            row.update(
                sha=hashlib.sha256(pcm.tobytes()).hexdigest(), seconds=len(pcm) / rate
            )
            sf.write(WORK / (row["id"] + ".wav"), pcm, rate, subtype="PCM_16")
            rows.append(row)
        if selected:
            raise ValueError("Missing audio")
    audit(rows, prior)
    rng.shuffle(rows)
    (WORK / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("shards", type=int, nargs="+")
    args = parser.parse_args()
    build(args.folder, args.shards)
