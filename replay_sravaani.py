"""Replay SraVaani on the exact speech spans logged by replay-panel.cjs."""

import hashlib
import json
from time import perf_counter

import numpy as np

from compare_streams import audio
from multilingual_panel import PANEL, recognizer


def replay():
    import torch

    with torch.jit.optimized_execution(False):
        decode = recognizer("sra6")
        decode(np.zeros(16000, dtype="f"))
        with (PANEL / "sra6-gated.jsonl").open("w") as out:
            for r in map(json.loads, (PANEL / "new.jsonl").read_text().splitlines()):
                x = audio(PANEL / (r["id"] + ".wav"))
                if (
                    hashlib.sha256((x * 32768).astype("<i2").tobytes()).hexdigest()
                    != r["sha"]
                ):
                    raise ValueError("Wrong audio")
                # Same original samples as the browser's full phrase review.
                x = np.pad(x, (0, -len(x) % 1280 + 5 * 1280))
                start = perf_counter()
                texts = [
                    decode(x[(first - 1) * 1280 : last * 1280])
                    for first, last, _ in r["frames"]
                ]
                ms = round((perf_counter() - start) * 1000)
                print(
                    json.dumps(
                        {
                            "id": r["id"],
                            "sha": r["sha"],
                            "ms": ms,
                            "text": " ".join(texts),
                        }
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    replay()
