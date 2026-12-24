"""Private, speaker-separated IndicVoices panel for the encoder experiment."""

import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

from adapt_panel import ROOT, audit, manifest, reference, terms

STORE = ROOT.parent / "acoustic"


def history():
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf8")) + manifest()


def checked(rows):
    old = history()
    used = {r["speaker"] for r in old}
    # Allow only earlier training speakers back into the training set.
    for r in rows:
        if r["split"] == "test" and r["speaker"] in used:
            raise ValueError("Test speaker previously used")
    audit(rows, [r for r in old if r["split"] != "train"])
    return rows


def read(group):
    return json.loads((STORE / (group + ".json")).read_text(encoding="utf8"))


def select(folder, group, shards):
    import duckdb
    import soundfile as sf

    if group not in ("first", "second", "tamil"):
        raise ValueError("Unknown panel")
    STORE.mkdir(exist_ok=True)
    path = STORE / (group + ".json")
    if path.exists():
        raise FileExistsError(path)
    db = duckdb.connect(config={"threads": 1, "memory_limit": "1800MB"})
    rng = random.Random(880 if group == "first" else 881)
    prior = history()
    held = {r["speaker"] for r in prior if r["split"] != "train"}
    old = {r["speaker"] for r in prior}
    existing = [] if group == "first" else read("first")
    if group == "tamil":
        existing = existing + read("second")
    old.update(r["speaker"] for r in existing)
    totals = Counter(r["speaker"] for r in existing)
    rows = []
    for lang, name in [("ta", "tamil")] if group == "tamil" else [("ml", "malayalam")]:
        paths = [
            next((folder / name).glob(f"train-{i:05}-*.parquet"))
            for i in (shards if lang == "ml" else [0, 1])
        ]
        candidates = []
        for idx, file in enumerate(paths):
            data = db.read_parquet(str(file))
            for sid, dist, duration, text, fn, scenario in data.select(
                "speaker_id,district,duration,unsanitized_normalized,audio_filepath.path,scenario"
            ).fetchall():
                if (
                    not sid
                    or sid in held
                    or not dist
                    or not 1.8 <= duration <= 12
                    or scenario not in ("Conversation", "Extempore")
                ):
                    continue
                ref = reference(text)
                if re.search("[ഀ-ൿ]" if lang == "ml" else "[஀-௿]", ref):
                    candidates.append(
                        (sid, dist, duration, ref, fn, idx, bool(terms(ref)))
                    )
        rng.shuffle(candidates)
        picks = {}

        def choose(
            split, limit, mixed, *, candidates=candidates, picks=picks, lang=lang
        ):
            counts = Counter()
            pool = [
                r
                for r in candidates
                if r[-1] == mixed and (split == "train" or r[2] <= 8)
            ]
            for _ in range(limit):
                best = min(
                    (
                        r
                        for r in pool
                        if r[0] not in held
                        and r[4] not in picks
                        and (
                            (split == "train" and totals[r[0]] < 30)
                            or (split == "test" and r[0] not in old)
                        )
                    ),
                    key=lambda r: (totals[r[0]], counts[r[1]]),
                    default=None,
                )
                if best is None:
                    break
                sid, dist, _, ref, fn, idx, _ = best
                if split == "test":
                    held.add(sid)
                totals[sid] += 1
                counts[dist] += 1
                picks[fn] = {
                    "speaker": sid,
                    "district": dist,
                    "lang": lang,
                    "mixed": mixed,
                    "refs": [ref],
                    "id": f"{group}-{lang}-{len(picks):04}",
                    "split": split,
                    "file": idx,
                }
            print(
                group,
                lang,
                split,
                mixed,
                sum(counts.values()),
                "districts",
                len(counts),
                flush=True,
            )

        if group != "first":
            choose("test", 40, True)
            if lang == "ml":
                choose("test", 15, False)
        if lang == "ml":
            choose("train", 2300 if group == "first" else 1500, True)
            choose("train", 300 if group == "first" else 200, False)
        for idx, file in enumerate(paths):
            keys = [k for k, v in picks.items() if v["file"] == idx]
            if not keys:
                continue
            data = db.read_parquet(str(file))
            for (item,) in (
                data.filter(duckdb.SQLExpression("audio_filepath.path").isin(*keys))
                .select("audio_filepath")
                .fetchall()
            ):
                row = picks.pop(item["path"])
                del row["file"]
                pcm, rate = sf.read(io.BytesIO(item["bytes"]), dtype="int16")
                if rate != 16000 or pcm.ndim != 1:
                    raise ValueError("Unexpected audio")
                row.update(
                    sha=hashlib.sha256(pcm.tobytes()).hexdigest(),
                    seconds=len(pcm) / rate,
                )
                sf.write(STORE / (row["id"] + ".wav"), pcm, rate, subtype="PCM_16")
                rows.append(row)
        if picks:
            raise ValueError("Missing recordings")
    checked(existing + rows)
    rng.shuffle(rows)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    import sys

    select(Path(sys.argv[1]), sys.argv[2], list(map(int, sys.argv[3:])))
