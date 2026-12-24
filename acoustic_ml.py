"""Supervised tuning of the Malayalam encoder's last cross-attention value projection."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from acoustic_panel import STORE, checked, read
from adapt_ml import BASE, load_audio, normalized
from score_speakers import versions
from shruti_review import FILES

BLOCK = "/mix.7/blocks.7/"
READOUT = [
    BLOCK + s + "_output_0" for s in ("Softmax_1", "Sigmoid_2", "Add_14", "MatMul_9")
]
READOUT += [
    "/mix.7/" + s + "_output_0"
    for s in ("ReduceSum", "Unsqueeze_12", "MatMul_1", "Add_4")
]
FEATURE = "/enc/Slice_1_output_0"


def trace_model(model, taps):
    import onnx
    import onnxruntime as ort

    graph = onnx.load(BASE / (model + ".onnx"))
    for name in taps:
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(
        graph.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )


def teacher(vocab, text):
    """Build a labelled prefix and retain alternative valid starting pieces."""
    import re

    tokens, positions, labels = [], [], []
    for i, word in enumerate(re.findall("[a-zA-Zഀ-ൿ]+", text.lower())):
        part = ("▁" if i else "") + word
        while part:
            valid = [
                vocab[part[:n]]
                for n in range(1, min(32, len(part)) + 1)
                if part[:n] in vocab
            ]
            if not valid:
                return tokens, positions, labels
            if part.startswith("▁") and len(valid) > 1:
                positions.append(len(tokens) + 1)
                labels.append([idx for idx in valid if idx != vocab.get("▁")])
            token = valid[-1]
            size = max(n for n in range(1, min(32, len(part)) + 1) if part[:n] in vocab)
            tokens.append(token)
            part = part[size:]
    return tokens, positions, labels


class Features:
    def __init__(self):
        from shruti_onnx import Shruti

        self.model = Shruti(BASE, threads=1)
        self.model.encoder = trace_model("encoder", [FEATURE])
        self.model.decoder = trace_model("decoder", READOUT)
        self.ids = {
            t: i
            for i, t in enumerate(self.model.vocab[: self.model.text])
            if not t.startswith("<")
        }

    def extract(self, row):
        if row["lang"] != "ml" or row["split"] != "train":
            raise ValueError("Only Malayalam training clips are allowed")
        m = self.model
        tokens, pos, labels = teacher(self.ids, versions(row["refs"][0])[1])
        if not pos or len(tokens) + 2 > m.cfg["max_tokens"]:
            return
        x = normalized(load_audio(row, STORE))
        f = m.frontend.run(None, {"audio": x[None]})[0]
        cross, h = m.encoder.run(
            ["cross", FEATURE],
            {"features": f, "frames": np.array([len(x) // m.cfg["hop"]], np.int64)},
        )
        inputs = {
            "tokens": np.array([[m.bos, m.tags["ml"], *tokens]], np.int64),
            "cross": cross,
            **m.init_state(1),
        }
        att, gate, res, out, skip, coeff, base, end = m.decoder.run(READOUT, inputs)
        # The tuned value columns enter only the final block. All earlier states,
        # attention probabilities and gate values are independent of these columns.
        pooled = att[0, :, pos, :] @ h[0]
        a = coeff[0, pos].mean(1)
        b = base[0, pos].mean(1) - skip[0, pos] * a
        targets = np.full((len(pos), 32), -1, np.int32)
        for i, indices in enumerate(labels):
            targets[i, : len(indices)] = indices
        return (
            pooled,
            gate[0, pos],
            res[0, pos],
            out[0, pos],
            a,
            b,
            targets,
            end[0, pos].mean(1),
        )


def frozen(device):
    import onnx
    import torch
    from onnx import numpy_helper as nh

    weights = {
        t.name: nh.to_array(t)
        for t in onnx.load(BASE / "decoder.onnx").graph.initializer
    }

    def get(name):
        return torch.tensor(weights[name + ".fp16"], device=device, dtype=torch.float32)

    def matrix(name):
        return torch.tensor(
            weights[name + "_quantized"] * weights[name + "_scale"], device=device
        )

    vocab = matrix("emb_T")[:, weights["perm"].copy()]
    out = matrix("blocks.7.cross_attn_out_proj_kernel")
    norm, mlp, final = [get("onnx::Mul_" + str(i)) for i in (7621, 7622, 7635)]
    d = {
        k: get("blocks.7.mlp." + k)
        for k in ("cond_v", "cond_u", "d1", "d2", "d3", "d4", "b2", "w1b", "w2b", "w3b")
    }
    kernels = [get("onnx::MatMul_" + str(k)) for k in (7625, 7629, 7633)]
    perms = [torch.tensor(weights[f"blocks.0.mlp.p{i}"], device=device) for i in (1, 2)]

    def rms(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    def proj(x, i):
        y = (kernels[i - 1] @ x.reshape(-1, 16, 32) @ d[f"w{i}b"]).flatten(1)
        return y[:, perms[i - 1]] if i < 3 else y

    def forward(delta, data):
        pooled, gate, res, orig, a, b = data[:6]
        change = (pooled.unsqueeze(-2) @ delta).flatten(1)
        x = res + norm * rms(orig + (change * gate) @ out)
        y = mlp * rms(x)
        c = 1 + (y @ d["cond_v"]).softmax(-1) @ d["cond_u"]
        z = torch.nn.functional.silu(proj(d["d1"] * y, 1) * c * d["d2"] + d["b2"])
        z = proj(proj(z, 2) * d["d3"], 3) * d["d4"]
        return (x + z) * a + b

    def logits(y):
        return (final * rms(y)) @ vocab

    return forward, logits


def cache(group):
    rows = [r for r in checked(read(group)) if r["split"] == "train"]
    feats = Features()
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(rows), 100):
            batch = rows[i : i + 100]
            values = [v for v in pool.map(feats.extract, batch) if v is not None]
            arrays = [np.concatenate(v) for v in zip(*values)]
            np.savez(
                STORE / f"{group}-{i}.npz", *arrays, hashes=[r["sha"] for r in batch]
            )
            print(group, i + len(batch), len(rows), flush=True)


def export(delta, folder):
    """Merge the 8x512x64 update into the last 512 columns of the value projection."""
    import onnx
    from onnx import numpy_helper as nh

    if delta.shape != (8, 512, 64) or not np.isfinite(delta).all():
        raise ValueError("Bad projection update")
    graph = onnx.load(BASE / "encoder.onnx")
    tensors = {t.name: t for t in graph.graph.initializer}
    q = nh.to_array(tensors["enc.cv_quantized"]).copy()
    scale = nh.to_array(tensors["enc.cv_scale"]).copy()
    if (
        q.shape != (512, 4096)
        or q.dtype != np.int8
        or np.any(nh.to_array(tensors["enc.cv_zero_point"]))
    ):
        raise ValueError("Expected original symmetric Shruti encoder")
    new = q[:, -512:] * scale[-512:] + delta.transpose(1, 0, 2).reshape(512, 512)
    scale[-512:] = np.abs(new).max(0) / 127
    q[:, -512:] = np.rint(new / scale[-512:]).clip(-127, 127).astype(np.int8)
    for key, array in (("enc.cv_scale", scale), ("enc.cv_quantized", q)):
        tensors[key].CopyFrom(nh.from_array(array, key))
    folder.mkdir(exist_ok=False)
    for name in FILES:
        if name != "encoder.onnx":
            shutil.copyfile(BASE / name, folder / name)
    onnx.save(graph, folder / "encoder.onnx")


def verify_encoder(folder):
    import onnx
    from onnx import numpy_helper as nh

    for name in FILES:
        if (
            name != "encoder.onnx"
            and (BASE / name).read_bytes() != (folder / name).read_bytes()
        ):
            raise ValueError("Non-encoder component changed")
    model = onnx.load(folder / "encoder.onnx")
    base = onnx.load(BASE / "encoder.onnx")
    originals = {t.name: t for t in base.graph.initializer}
    changed = False
    for t in model.graph.initializer:
        if t.name in {"enc.cv_quantized", "enc.cv_scale"}:
            ref = originals[t.name]
            a, b = nh.to_array(ref), nh.to_array(t)
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or not np.isfinite(b).all()
                or not np.array_equal(a[..., :-512], b[..., :-512])
            ):
                raise ValueError("Unexpected encoder edit")
            if t.name == "enc.cv_quantized":
                changed = not np.array_equal(a, b)
            t.CopyFrom(ref)
    if model != base or not changed:
        raise ValueError("Expected only a final value projection update")


def batches(group):
    rows = [r for r in checked(read(group)) if r["split"] == "train"]
    for i in range(0, len(rows), 100):
        with np.load(STORE / f"{group}-{i}.npz") as data:
            if list(data["hashes"]) != [r["sha"] for r in rows[i : i + 100]]:
                raise ValueError("Training cache does not match panel")
            yield [data[f"arr_{j}"] for j in range(8)]


def fit(groups, prefix):
    """Backpropagate labelled word-start loss through a frozen final decoder block."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(880)
    torch.set_num_threads(3)
    checked([row for group in groups for row in read(group)])
    vocab = json.loads((BASE / "shruti.json").read_text(encoding="utf8"))["vocab"]
    english = torch.tensor(
        [v.startswith("▁") and v[1:].isascii() and v[1:].isalpha() for v in vocab],
        device=device,
    )
    forward, logits = frozen(device)
    delta = torch.zeros(8, 512, 64, device=device, requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=0.001, weight_decay=0.05)
    chunks = [chunk for group in groups for chunk in batches(group)]
    data = [torch.from_numpy(np.concatenate(v)).to(device) for v in zip(*chunks)]
    del chunks
    n = len(data[0])
    print(
        device, n, "positions", int(english[data[6][:, 0]].sum()), "English", flush=True
    )
    with torch.no_grad():
        x = [a[:512] for a in data]
        error = (forward(delta, x) - x[-1]).square().mean().sqrt() / x[
            -1
        ].square().mean().sqrt()
        print("Frozen suffix relative RMS error", error.item(), flush=True)
        if not error.item() < 1e-4:
            raise ValueError("Training suffix differs from ONNX")
    for epoch in range(1, 5):
        total = 0
        for idx in torch.randperm(n, device=device).split(192):
            x = [v[idx] for v in data]
            tags = x[6].long()
            scores = logits(forward(delta, x))
            # A labelled word can begin with multiple valid subwords. Marginalize them.
            lp = scores.log_softmax(1)
            good = lp.gather(1, tags.clamp_min(0)).masked_fill(tags < 0, -torch.inf)
            loss = -good.logsumexp(1)
            weight = torch.where(english[tags[:, 0]], 1.25, 1.0)
            with torch.no_grad():
                target = logits(x[-1]).softmax(1)
                # De-emphasize suspect alignments from the approximate tokenization.
                confidence = (
                    target.gather(1, tags.clamp_min(0)).masked_fill(tags < 0, 0).sum(1)
                )
                weight *= (confidence / 0.05).clamp(max=1.0)
            preserve = -(target * lp).sum(1)
            objective = (weight * loss + 2 * preserve).mean()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_([delta], 1.0)
            opt.step()
            total += loss.detach().sum()
        print(
            "epoch",
            epoch,
            "loss",
            float(total) / n,
            "delta",
            delta.detach().std().item(),
            flush=True,
        )
        if epoch in (1, 2, 4):
            folder = STORE / f"{prefix}-{epoch}"
            export(delta.detach().cpu().numpy(), folder)
            verify_encoder(folder)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "cache":
        cache(sys.argv[2])
    elif sys.argv[1] == "fit":
        fit(sys.argv[3:], sys.argv[2])
