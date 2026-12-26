"""Independent round trip through the installed Whisper large-v3-turbo."""

import argparse
import json
import os
import sys
from pathlib import Path

from cases import ROOT, panel


def run(names):
    for folder in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
    import soundfile as sf
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    model = WhisperModel(
        str(ROOT.parents[1] / "turbo"),
        device="cuda",
        compute_type="float16",
        local_files_only=True,
    )
    for name in names:
        output = ROOT / name
        meta = jsonlines(output / "times.jsonl")
        with (output / "heard.jsonl").open("w", encoding="utf8") as f:
            for ident, _, _, _ in panel():
                if ident not in meta:
                    continue
                lang = ident.split("-")[-1]
                x, sr = sf.read(output / (ident + ".wav"), dtype="float32")
                segments, _ = model.transcribe(
                    resample_poly(x, 16000, sr),
                    language=lang,
                    beam_size=3,
                    temperature=0.0,
                    condition_on_previous_text=False,
                )
                print(
                    json.dumps(
                        {
                            "id": ident,
                            "heard": " ".join(s.text for s in segments).strip(),
                        }
                    ),
                    file=f,
                    flush=True,
                )
        print(name, len(meta), flush=True)


def jsonlines(path):
    return {
        r["id"]: r
        for r in map(json.loads, path.read_text(encoding="utf8").splitlines())
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    run(**vars(p.parse_args()))
