"""Fresh speaker panel and paired CPU/live timing for the local Shruti path."""

import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from acoustic_panel import STORE, checked, history, read, reference, terms
from adapt_eval import evaluate, live, summarize
from adapt_ml import load_audio, normalized
from shruti_review import ROOT

FIRST = STORE.parent / "speed"
ACCURACY = "--accuracy" in sys.argv
ROUTING = "--routing" in sys.argv or ACCURACY
FINAL = "--final" in sys.argv or ROUTING
CONFIRM = "--confirm" in sys.argv or FINAL
DIR = STORE.parent / ("speed-final" if FINAL else "speed-confirm") if CONFIRM else FIRST


if ROUTING:
    DIR = STORE.parent / ("accuracy" if ACCURACY else "routing")


def previous():
    prior = json.loads((FIRST / "panel.json").read_text()) if CONFIRM else []
    if FINAL:
        prior += json.loads((STORE.parent / "speed-confirm" / "panel.json").read_text())
    if ROUTING:
        prior += json.loads((STORE.parent / "speed-final" / "panel.json").read_text())
    if ACCURACY:
        prior += json.loads((STORE.parent / "routing" / "panel.json").read_text())
    return prior


def earlier():
    return history() + previous() + read("first") + read("second") + read("tamil")


def panel(folder):
    import duckdb
    import soundfile as sf

    DIR.mkdir(exist_ok=True)
    if (DIR / "panel.json").exists():
        raise FileExistsError("Use an empty speed panel")
    seen = {r["speaker"] for r in earlier()}
    seed = 885 if ROUTING else 884 if FINAL else 883 if CONFIRM else 882
    rng = random.Random(886 if ACCURACY else seed)
    count = 20 if ROUTING else 12 if CONFIRM else 40
    scripts = {"ta": "[஀-௿]", "ml": "[ഀ-ൿ]", "hi": "[ऀ-ॿ]"}
    rows = []
    db = duckdb.connect(config={"threads": 1, "memory_limit": "1500MB"})
    for lang, name, indices in [
        ("ml", "malayalam", [24, 25]),
        ("ta", "tamil", [24, 25] if ROUTING else [0, 1]),
        *([("hi", "hindi", [0])] if ACCURACY else []),
    ]:
        paths = [next((folder / name).glob(f"train-{i:05}-*.parquet")) for i in indices]
        ds = db.read_parquet(list(map(str, paths)))
        pool = []
        for sid, dist, text, fn in (
            ds.filter(
                "duration between 2 and 7 and scenario in ('Conversation','Extempore')"
            )
            .select("speaker_id,district,unsanitized_normalized,audio_filepath.path")
            .fetchall()
        ):
            if sid and dist and sid not in seen:
                ref = reference(text)
                if terms(ref) and re.search(scripts[lang], ref):
                    pool.append((sid, dist, ref, fn))
        rng.shuffle(pool)
        picks = {}
        counts = Counter()
        for i in range(12 if ACCURACY else count):
            sid, dist, ref, fn = min(
                (x for x in pool if x[0] not in seen), key=lambda x: counts[x[1]]
            )
            seen.add(sid)
            counts[dist] += 1
            picks[fn] = {
                "id": f"{lang}-{i:03}",
                "speaker": sid,
                "district": dist,
                "split": "test",
                "refs": [ref],
                "lang": lang,
                "mixed": True,
            }
        for (item,) in (
            ds.filter(duckdb.SQLExpression("audio_filepath.path").isin(*picks))
            .select("audio_filepath")
            .fetchall()
        ):
            row = picks.pop(item["path"])
            pcm, rate = sf.read(io.BytesIO(item["bytes"]), dtype="int16")
            assert rate == 16000 and pcm.ndim == 1
            sf.write(DIR / (row["id"] + ".wav"), pcm, rate, subtype="PCM_16")
            row["sha"] = hashlib.sha256(pcm.tobytes()).hexdigest()
            rows.append(row)
        assert not picks
        print(lang, len(counts), flush=True)
    rng.shuffle(rows)
    checked(rows + previous() + read("first") + read("second") + read("tamil"))
    (DIR / "panel.json").write_text(json.dumps(rows))


def rows():
    data = json.loads((DIR / "panel.json").read_text())
    checked(data + previous() + read("first") + read("second") + read("tamil"))
    return data


def stream(mode):
    from urllib.request import urlopen

    if mode not in ("before", "after"):
        raise ValueError("Use before or after")
    with urlopen("http://127.0.0.1:8765/engines", timeout=3) as response:
        status = json.load(response)
        if ROUTING and status.get("fastShruti"):
            raise ValueError("Use the same regular decoder in both runs")
        if bool(status.get("routeConfidence" if ROUTING else "fastShruti")) != (
            mode == "after"
        ):
            raise ValueError("Wrong Shruti decoder")
    data = [r for r in rows() if ROUTING or int(r["id"][-3:]) < 16]
    out = live(data, False, encoder=True, directory=DIR)
    (DIR / (mode + ".json")).write_text(json.dumps(out))
    print([summarize(t) for t in evaluate(data, out) if t["n"]])


def paired():
    from shruti_onnx import Shruti

    from shruti_review import install_fast_decoder

    output = []
    for lang, folder in [("ml", ROOT / "ml-encoder"), ("ta", ROOT / "ta")]:
        models = [Shruti(folder, threads=2) for _ in range(2)]
        install_fast_decoder(models[1], folder)
        for model in models:
            model.transcribe(np.full(8000, 0.002, dtype="f"), beams=1)
        for i, r in enumerate(row for row in rows() if row["lang"] == lang):
            x = normalized(load_audio(r, DIR))
            results = [None, None]
            for j in (i % 2, 1 - i % 2):
                start = perf_counter()
                text = models[j].transcribe(x, beams=1)["text"]
                results[j] = {"text": text, "ms": (perf_counter() - start) * 1000}
            output.append({"id": r["id"], "sha": r["sha"], "pair": results})
        print(lang, "done", flush=True)
    (DIR / "paired.json").write_text(json.dumps(output))


def audit_selection():
    """Compare confidence vetoes with a direct specialist decode, outside live timing."""
    from code_mix import english_forms
    from score_speakers import score
    from shruti_review import configure, recognize
    from word_selection import call_spellings

    if not ROUTING:
        raise ValueError("Use --routing for the selection audit")
    configure(["--ml-encoder"])
    data = rows()
    out = json.loads((DIR / "after.json").read_text())
    evaluate(data, out)
    for r, p in zip(data, out):
        if p["decision"] != "gama-confidence":
            continue
        x = load_audio(r, DIR)
        candidate = recognize(np.pad(x, (0, (-len(x)) % 1280)), p["pair"], scored=True)
        if not candidate:
            raise RuntimeError("Missing specialist decode")
        alternative = score(r, call_spellings(english_forms(candidate)))
        chosen = score(r, p["text"])
        print(
            r["lang"],
            "WER chosen vs direct",
            round(chosen["wer"], 3),
            round(alternative["wer"], 3),
            "English",
            chosen["hits"],
            alternative["hits"],
        )


def regression():
    """Replay earlier wrong-pair turns separately from fresh speakers."""
    if not ROUTING:
        raise ValueError("Use --routing for the routing diagnostic")
    folder = STORE.parent / "speed-final"
    prior = json.loads((folder / "panel.json").read_text())
    before = json.loads((folder / "before.json").read_text())
    evaluate(prior, before)
    mistakes = [
        r for r, p in zip(prior, before) if p["pair"] and p["pair"] != r["lang"]
    ]
    if not mistakes:
        raise ValueError("No prior wrong-pair turns")
    out = live(mistakes, False, encoder=True, directory=folder)
    print(
        "Prior wrong pairs",
        Counter((r["lang"], p["pair"], p["source"]) for r, p in zip(mistakes, out)),
    )
    (DIR / "regression.json").write_text(json.dumps(out))


def report():
    panel = rows()
    if not CONFIRM:
        direct = {r["id"]: r for r in json.loads((DIR / "paired.json").read_text())}
        for i in (0, 1):
            out = [
                dict(
                    id=r["id"], sha=direct[r["id"]]["sha"], **direct[r["id"]]["pair"][i]
                )
                for r in panel
            ]
            print(
                "direct",
                i,
                [summarize(t) for t in evaluate(panel, out) if t["n"]],
                np.percentile([p["ms"] for p in out], [50, 95]),
            )
        print(
            "changed",
            sum(r["pair"][0]["text"] != r["pair"][1]["text"] for r in direct.values()),
        )
    data = [r for r in panel if ROUTING or int(r["id"][-3:]) < 16]
    for name in ["before", "after"]:
        out = json.loads((DIR / (name + ".json")).read_text())
        print(name, [summarize(t) for t in evaluate(data, out) if t["n"]])
        print(Counter((r["lang"], p["source"], p["pair"]) for r, p in zip(data, out)))
        if ROUTING:
            print(
                "Correct, wrong, no route",
                sum(r["lang"] == p["pair"] for r, p in zip(data, out)),
                sum(
                    bool(p["pair"]) and r["lang"] != p["pair"]
                    for r, p in zip(data, out)
                ),
                sum(not p["pair"] for p in out),
            )
            print("Selection", Counter(p.get("decision", p["source"]) for p in out))
        for key in ("first_ms", "stable_ms", "tail_ms"):
            print(
                key,
                np.percentile([p[key] for p in out if p[key] is not None], [50, 95]),
            )


if __name__ == "__main__":
    if sys.argv[1] == "panel":
        panel(Path(sys.argv[2]))
    elif sys.argv[1] == "paired":
        paired()
    elif sys.argv[1] == "audit":
        audit_selection()
    elif sys.argv[1] == "regression":
        regression()
    elif sys.argv[1] == "report":
        report()
    else:
        stream(sys.argv[1])
