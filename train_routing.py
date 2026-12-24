"""Fit a Tamil versus Malayalam classifier on prior local Swara panels."""

import json
from pathlib import Path

import numpy as np

from adapt_ml import load_audio
from speaker_panel import ROOT

MODEL = Path(__file__).parent / "gama" / "language.npz"


def examples():
    for folder in [
        ROOT,
        ROOT.parent / "speed",
        ROOT.parent / "speed-confirm",
        ROOT.parent / "speed-final",
    ]:
        name = "manifest.json" if folder == ROOT else "panel.json"
        for row in json.loads((folder / name).read_text(encoding="utf8")):
            yield row, folder


def fit(x, y):
    # Standardize per dimension. The exported linear score folds in centering and scaling.
    mean = x.mean(0)
    std = x.std(0).clip(0.001)
    z = (x - mean) / std
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 1500, z.T @ (y - y.mean())) / std
    return w, y.mean() - mean @ w


def train():
    import torch

    from gama_stream import Gama, Stream

    model = Gama("cuda")
    model.prepare_graph()
    features = []
    labels = []
    validation = []
    seen = set()
    with torch.inference_mode():
        for row, folder in examples():
            if row["speaker"] in seen:
                raise ValueError("Repeated speaker")
            seen.add(row["speaker"])
            samples = load_audio(row, folder)[: 80 * 1280]
            length = len(samples) // 1280
            if length < 16:
                continue
            stream = Stream(model, chunk=1)
            x = torch.as_tensor(
                np.pad(samples, (0, (-len(samples)) % 12800)), device=model.device
            )
            front = model.frontend(x)
            states = (
                torch.cat(
                    [
                        model.step(stream, front[:, k : k + 10]).clone()
                        for k in range(0, length, 10)
                    ],
                    1,
                )[0]
                .float()
                .cpu()
                .numpy()
            )
            cut = length // 8 * 8
            segments = [states[6:i] for i in sorted({16, min(32, cut), cut})]
            vectors = [np.concatenate((a.mean(0), a.std(0))) for a in segments]
            label = 1 if row["lang"] == "ta" else -1
            if folder == ROOT:
                features.extend(vectors)
                labels.extend([label] * len(vectors))
            else:
                validation.append((vectors[-1], label))
    w, b = fit(np.asarray(features, dtype=np.float64), np.array(labels))
    np.savez(MODEL, w=w.astype("f"), b=np.float32(b))
    print(len(seen), "speakers", len(features), "training windows")
    for threshold in [0, 0.15, 0.25, 0.35, 0.5, 0.65]:
        pred = [(v @ w + b) * y for v, y in validation if abs(v @ w + b) >= threshold]
        print(
            threshold, sum(p > 0 for p in pred), "/", len(pred), "of", len(validation)
        )


if __name__ == "__main__":
    train()
