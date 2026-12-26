"""Create an offline player beside the local synthetic test audio."""

import json
import os
from pathlib import Path

from cases import ROOT, panel
from listen import jsonlines


def build():
    systems = {}
    for log in sorted(ROOT.glob("*-cuda-*/times.jsonl")):
        folder = log.parent
        name, steps, _, precision = folder.name.split("-")
        label = {"f5": "IndicF5", "dh": "DhVaani", "dhee": "Dhee-Indic-F5"}[name]
        systems[folder.name] = {
            "name": f"{label} · {steps} steps · {precision.upper()}",
            "times": jsonlines(log),
        }
    if not systems:
        raise SystemExit("Generate CUDA samples before building the player")
    prompts = [
        {
            "key": k,
            "file": os.path.relpath(path, ROOT).replace(os.sep, "/"),
            "source": src,
            "target": dst,
        }
        for k, path, src, dst in panel()
    ]
    html = Path(__file__).with_name("player.html").read_text(encoding="utf8")
    data = json.dumps({"systems": systems, "prompts": prompts}).replace("<", "\\u003c")
    (ROOT / "listen.html").write_text(
        html.replace('"__PANEL__"', data), encoding="utf8"
    )


if __name__ == "__main__":
    build()
