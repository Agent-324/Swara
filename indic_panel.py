"""Add an independent extempore speech test from IndicVoices validation."""

import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from speaker_panel import ROOT, terms


def annotate(m):
    word = m[1]
    if re.search(
        r"noise|stammer|talking|breath|inhal|unintelligible|laugh|cough|horn|pause|sigh|clap|vocal|overlap|background|^u+h+$|^umm|^hmm|music|lipsmack|silence|whisper|sniff|swallow",
        word,
        re.IGNORECASE,
    ):
        return ""
    return "{" + word + "}" if re.fullmatch("[a-zA-Z][a-zA-Z '-]{1,32}", word) else ""


def add_indic(folder, fusion=False, words=False, calls=False, primary=False, stable=False, verify=False):
    import duckdb
    import soundfile as sf

    stable = stable or verify
    words = words or calls or primary or stable
    rng = random.Random(19044 if calls else 19043 if words else 19042 if fusion else 19041)
    db = duckdb.connect(config={"threads": 2, "memory_limit": "600MB"})
    data = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    prefix = "calls" if calls else "words" if words else "fusion-iv" if fusion else "extra"
    if primary:
        prefix = "primary"
        rng = random.Random(19045)
    if stable:
        prefix = "verify" if verify else "stable"
        rng = random.Random(19047 if verify else 19046)
    data = [x for x in data if not x["id"].startswith(prefix + "-")]
    extra = []
    seen = {x["speaker"] for x in data} if fusion or words else set()
    for lang, name in (("ta", "tamil"), ("ml", "malayalam")):
        shard = "valid-00001*.parquet" if words else "valid-00000*.parquet"
        if stable:
            ds = db.read_parquet(str(next((folder / name).glob("train-00000*.parquet"))))
        elif primary:
            ds = db.read_parquet(str(folder / name / "valid-*.parquet"))
        else:
            ds = db.read_parquet(str(next((folder / name).glob(shard))))
        rows = ds.select(
            "speaker_id,district,gender,duration,unsanitized_normalized,"
            "audio_filepath.path,scenario"
        ).fetchall()
        rng.shuffle(rows)
        candidates = []
        for sid, district, gender, length, reference, fn, scenario in rows:
            if not (1.8 <= length <= (9 if primary else 8) and district):
                continue
            if scenario not in (("Conversation", "Extempore") if words else ("Extempore",)):
                continue
            ref = re.sub(r"\[([^\]]+)\]", annotate, re.sub(r"<[^>]+>", " ", reference))
            if fusion or words:
                ref = re.sub(r"\{(?:ugh|tsk)\}", " ", ref, flags=re.IGNORECASE)
            if terms(ref) and re.search("[஀-௿ഀ-ൿ]", ref):
                candidates.append((sid, district, gender, ref, fn, scenario))
        counts = Counter()
        selected = {}
        for i in range(40 if calls or verify else 20 if fusion else 50):
            remaining = [r for r in candidates if r[0] not in seen]
            if not remaining:
                break
            sid, district, gender, ref, fn, scenario = min(remaining, key=lambda r: counts[r[1]])
            counts[district] += 1
            seen.add(sid)
            selected[fn] = {
                "id": f"{prefix}-{lang}-{i:03}",
                "lang": lang,
                "split": "fusion" if fusion else prefix,
                "scenario": scenario,
                "speaker": sid,
                "district": district,
                "gender": gender,
                "refs": [ref],
            }
        print(lang, len(selected), len(counts))
        audio_rows = (
            ds.filter(duckdb.SQLExpression("audio_filepath.path").isin(*selected)) if stable else ds
        )
        for (item,) in audio_rows.select("audio_filepath").fetchall():
            if item["path"] not in selected:
                continue
            row = selected.pop(item["path"])
            samples, rate = sf.read(io.BytesIO(item["bytes"]), dtype="int16")
            assert rate == 16000 and samples.ndim == 1
            row["seconds"] = len(samples) / rate
            row["sha"] = hashlib.sha256(samples.tobytes()).hexdigest()
            sf.write(ROOT / (row["id"] + ".wav"), samples, rate, subtype="PCM_16")
            extra.append(row)
        assert not selected
    if words:
        assert len(extra) == (80 if calls or verify else 100)
    rng.shuffle(extra)
    data.extend(extra)
    assert len({r["sha"] for r in data}) == len(data)
    (ROOT / "manifest.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    add_indic(
        Path(sys.argv[1]),
        "--fusion" in sys.argv[2:],
        "--words" in sys.argv[2:],
        "--calls" in sys.argv[2:],
        "--primary" in sys.argv[2:],
        "--stable" in sys.argv[2:],
        "--verify" in sys.argv[2:],
    )
