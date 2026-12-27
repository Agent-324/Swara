"""Build a local listening comparison from local evaluation recordings."""

import json
from pathlib import Path

from paired import ROOT, decoder_inputs


def build():
    rows = []
    for name, _, text, target in decoder_inputs():
        for folder in ("decoder-light", "decoder-eval"):
            for mode in ("ref", "default", "decoder", "combined"):
                if not (ROOT / folder / f"{name}.{mode}.wav").is_file():
                    raise FileNotFoundError(
                        f"Render {folder} before generating the comparison"
                    )
        rows.append([name, text, target])
    page = Path(__file__).with_name("decoder-listen.html").read_text(encoding="utf-8")
    human = []
    index = ROOT / "listening-ml/index.json"
    if index.is_file():
        human = json.loads(index.read_text(encoding="utf8"))
        for i, (name, src, tgt) in enumerate(human):
            if name != f"human{i}-ml" or src != tgt:
                raise ValueError("Invalid same-utterance trial")
            for mode in ("ref", "dh", "dhee"):
                if not (index.parent / f"{name}.{mode}.wav").is_file():
                    raise FileNotFoundError("Incomplete Malayalam controls")
    page = page.replace("/*HUMAN*/[]", json.dumps(human).replace("<", "\\u003c"))
    (ROOT / "compare-decoder.html").write_text(
        page.replace("/*PANEL*/[]", json.dumps(rows).replace("<", "\\u003c")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
