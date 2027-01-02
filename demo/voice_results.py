"""Offline paired acoustic and Shruti checks for voice_trial and maya_trial."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def shortlist(records):
    """Offline triage only. Never infer a human preference from these proxies."""
    pairs = {(r["id"], r["arm"]): r for r in records}
    chosen = []
    for a in records:
        if a["arm"] != "baseline" or a["lang"] != "ml":
            continue
        b = pairs.get((a["id"], "tuned"))
        if not b or b.get("invalid") or a.get("invalid"):
            continue
        if b.get("different_text"):
            # Alternate wording requires bilingual review before promotion.
            continue
        if b["seconds"] >= a["seconds"] or b["edits"] > a["edits"]:
            continue
        if all(b[k] >= a[k] for k in ("identity", "energy", "pitch")):
            chosen.append(a["id"])
    return chosen


def run(folder):
    from scipy.signal import resample_poly
    from score import corr, distance, extractor, normal

    from shruti_review import recognize

    features = extractor()
    data = json.loads((folder / "cases.json").read_text(encoding="utf8"))
    records = []
    for row in data:
        name = row["id"] + ".wav"
        ref = folder / "ref" / name
        v, p, e = features(ref)
        for arm in ("baseline", "tuned", "maya"):
            path = folder / arm / name
            if not path.exists():
                continue
            dest, sr = sf.read(path, dtype="float32")
            rec = {
                "id": row["id"],
                "lang": row["target"],
                "arm": arm,
                "seconds": len(dest) / sr,
                "source": sf.info(ref).duration,
            }
            if row["target"] == "ml":
                script = row.get("translations", {}).get(arm, row["translation"])
                rec["different_text"] = script != row["translation"]
                goal = normal(script)
                text = recognize(resample_poly(dest, 16000, sr), "ml")
                if text is None:
                    raise RuntimeError("Local Malayalam Shruti required")
                rec.update(chars=len(goal), edits=distance(goal, normal(text)))
            try:
                w, f, g = features(path)
                rec.update(identity=float(w @ v), pitch=corr(p, f), energy=corr(e, g))
            except ValueError:
                rec.update(invalid=True)
            records.append(rec)
    (folder / "measures.json").write_text(
        json.dumps(records, allow_nan=False), encoding="utf8"
    )
    (folder / "shortlist.json").write_text(
        json.dumps(shortlist(records)), encoding="utf8"
    )
    for lang in ("ml", "en"):
        for arm in ("baseline", "tuned", "maya"):
            rows = [r for r in records if r["lang"] == lang and r["arm"] == arm]
            if not rows:
                continue
            good = [r for r in rows if not r.get("invalid")]
            metrics = {
                k: round(float(np.mean([r[k] for r in good])), 3)
                for k in ("identity", "pitch", "energy")
                if good
            }
            if lang == "ml":
                metrics["cer"] = round(
                    100 * sum(r["edits"] for r in rows) / sum(r["chars"] for r in rows),
                    2,
                )
            print(
                folder.name,
                lang,
                arm,
                len(rows),
                "invalid",
                len(rows) - len(good),
                "seconds",
                round(sum(r["seconds"] for r in rows), 3),
                metrics,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    for location in parser.parse_args().folders:
        run(location)
