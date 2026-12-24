"""Train a regularized script switch in Shruti's existing Malayalam output head."""

import hashlib
import re
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from adapt_panel import WORK, manifest
from compare_streams import audio
from score_speakers import versions
from shruti_review import FILES, ROOT

BASE = ROOT / "ml"


def load_audio(row, directory=WORK):
    x = audio(directory / (row["id"] + ".wav"))
    if hashlib.sha256((x * 32768).astype("<i2").tobytes()).hexdigest() != row["sha"]:
        raise ValueError("Unexpected recording")
    return x


def normalized(x):
    return x * min(128.0, 0.75 / max(float(np.max(np.abs(x))), 1e-5))


def english_starts(vocab):
    return np.array([bool(re.fullmatch("▁[A-Za-z]+", v)) for v in vocab])


def inputs():
    import onnx
    from shruti_onnx import Shruti

    model = Shruti(BASE, threads=2)
    graph = onnx.load(BASE / "decoder.onnx")
    (node,) = [n for n in graph.graph.node if "emb_T_quantized" in n.input]
    (quant,) = [n for n in graph.graph.node if node.input[0] in n.output]
    if quant.op_type != "DynamicQuantizeLinear" or model.languages[0] != "ml":
        raise ValueError("Expected Shruti Malayalam int8 output projection")
    # Only the training session exposes the hidden state. Export uses the original graph.
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(
            quant.input[0], onnx.TensorProto.FLOAT, [None, model.cfg["dim"]]
        )
    )
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    model.decoder = ort.InferenceSession(
        graph.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    return model


def examples(model, rows):
    # Feed the labelled prefix, picking the decoder's preferred valid segmentation.
    vocab = model.vocab
    mask = english_starts(vocab)[: model.text]
    ids = {t: i for i, t in enumerate(vocab[: model.text]) if not t.startswith("<")}
    longest = max(map(len, ids))
    data = []
    for n, row in enumerate(rows):
        if row["split"] != "train" or row["lang"] != "ml":
            raise ValueError("Only training audio may enter the optimizer")
        text = "▁".join(re.findall("[a-zA-Zഀ-ൿ]+", versions(row["refs"][0])[1].lower()))
        if not text:
            continue
        cross = model.encode(normalized(load_audio(row)))
        state = model.init_state(1)

        def step(tok, cross=cross, state=state):
            out = model.decoder.run(
                None, {"tokens": np.array([[tok]], np.int64), "cross": cross, **state}
            )
            state.update(zip(model.state_names, out[1:-1], strict=True))
            return out[0][0, 0, : model.text], out[-1].reshape(-1)

        step(model.bos)
        prev = model.tags["ml"]
        for _ in range(min(len(text) + 1, model.cfg["max_tokens"] - 2)):
            logits, hidden = step(prev)
            valid = [
                ids[text[:i]]
                for i in range(1, min(len(text), longest) + 1)
                if text[:i] in ids
            ]
            if text and not valid:
                break
            prev = max(valid, key=logits.__getitem__) if text else model.eos
            # Collapse the fixed vocabulary logits into English opening vs all other tokens.
            # Vanishing probabilities have negligible gradients. Keep all positive examples.
            if mask[prev] or logits[mask].max() > logits.max() - 14:
                p = np.exp(logits - logits.max(), dtype=np.float64)
                odds = np.log(p[mask].sum()) - np.log(p[~mask].sum())
                data.append((hidden.copy(), odds, float(mask[prev])))
            if not text:
                break
            text = text[len(vocab[prev]) :]
        if (n + 1) % 100 == 0:
            print("Training features", n + 1, "/", len(rows), flush=True)
    x, offset, y = map(np.asarray, zip(*data))
    return x, offset, y


def fit(x, offset, y, ridge=1.0):
    """L2-regularized logistic regression with the frozen ASR log odds as offset."""
    if len(np.unique(y)) != 2 or not all(np.isfinite(a).all() for a in (x, offset, y)):
        raise ValueError("Expected both scripts and finite features")
    features = np.column_stack((x, np.ones(len(y))))
    penalty = np.full(features.shape[1], ridge)
    penalty[-1] = 10
    w = np.zeros(features.shape[1])
    for _ in range(12):
        pred = 1 / (1 + np.exp(-np.clip(offset + features @ w, -40, 40)))
        gradient = features.T @ (pred - y) + penalty * w
        hessian = (features.T * (pred * (1 - pred))) @ features + np.diag(penalty)
        change = np.linalg.solve(hessian, gradient)
        w -= change
        if np.linalg.norm(change) < 1e-6:
            break
    return w


def export(folder, vocab, w):
    import onnx
    from onnx import numpy_helper as nh

    graph = onnx.load(BASE / "decoder.onnx")
    tensors = {t.name: t for t in graph.graph.initializer}

    def get(key):
        return nh.to_array(tensors[key]).copy()

    def save(key, array):
        tensors[key].CopyFrom(nh.from_array(array, key))

    mask = english_starts(vocab)
    bias = get("logit_bias.fp16")
    bias[mask] += w[-1]
    save("logit_bias.fp16", bias)
    if np.any(w[:-1]):
        # The decoder gathers columns through a permutation before adding the bias.
        cols = get("perm")[mask]
        weights = get("emb_T_quantized")
        scales = get("emb_T_scale")
        if np.any(get("emb_T_zero_point")) or weights.dtype != np.int8:
            raise ValueError("Expected symmetric int8 projection")
        effective = weights[:, cols] * scales[cols] + w[:-1, None]
        scales[cols] = np.abs(effective).max(axis=0) / 127
        weights[:, cols] = (
            np.rint(effective / scales[cols]).clip(-127, 127).astype(np.int8)
        )
        save("emb_T_quantized", weights)
        save("emb_T_scale", scales)
    folder.mkdir(parents=True, exist_ok=False)
    for f in FILES:
        if f != "decoder.onnx":
            shutil.copyfile(BASE / f, folder / f)
    onnx.save(graph, folder / "decoder.onnx")


def verify_pack(folder):
    """Reject unrelated graph changes or projection edits outside English word starts."""
    import json

    import onnx
    from onnx import numpy_helper as nh

    for name in FILES:
        if (
            name != "decoder.onnx"
            and (BASE / name).read_bytes() != (folder / name).read_bytes()
        ):
            raise ValueError("Unexpected change to " + name)
    base = onnx.load(BASE / "decoder.onnx")
    candidate = onnx.load(folder / "decoder.onnx")
    mask = english_starts(
        json.loads((BASE / "shruti.json").read_text(encoding="utf8"))["vocab"]
    )
    tensors = {t.name: t for t in base.graph.initializer}
    allowed = np.zeros_like(mask)
    allowed[nh.to_array(tensors["perm"])[mask]] = True
    changed = set()
    for tensor in candidate.graph.initializer:
        key = tensor.name
        if key not in {"logit_bias.fp16", "emb_T_quantized", "emb_T_scale"}:
            continue
        before, after = nh.to_array(tensors[key]), nh.to_array(tensor)
        visible = mask if key == "logit_bias.fp16" else allowed
        if (
            before.shape != after.shape
            or before.dtype != after.dtype
            or not np.isfinite(after).all()
            or not np.array_equal(before[..., ~visible], after[..., ~visible])
        ):
            raise ValueError("Invalid update to " + key)
        if not np.array_equal(before, after):
            changed.add(key)
        tensor.CopyFrom(tensors[key])
    if base != candidate or "emb_T_quantized" not in changed:
        raise ValueError(
            "Expected a trained output projection on the original decoder graph"
        )


def train():
    rows = [r for r in manifest() if r["split"] == "train"]
    model = inputs()
    with ThreadPoolExecutor(3) as pool:
        chunks = list(
            pool.map(lambda part: examples(model, part), [rows[i::3] for i in range(3)])
        )
    x, offset, y = (np.concatenate(pieces) for pieces in zip(*chunks))
    print(x.shape, int(y.sum()), flush=True)
    # Compare two amounts of regularization and two costs of missing an English switch.
    for ridge in (1, 5):
        w = fit(x, offset, y, ridge)
        print(
            "ridge", ridge, "offset", w[-1], "norm", np.linalg.norm(w[:-1]), flush=True
        )
        for cost in (1, 3):
            adjusted = w.copy()
            adjusted[-1] += np.log(cost)
            export(WORK / f"switch-{ridge}-{cost}", model.vocab, adjusted)


if __name__ == "__main__":
    train()
