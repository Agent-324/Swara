"""Offline Malayalam token adaptation on the local, speaker-separated IndicVoices panel."""

import argparse
import json
import random
import re
import unicodedata

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .engines import ROOT, Cloner, audio
from .fast_decoder import inference_activations

STORE = ROOT.parent / "acoustic"
OUT = ROOT / "adaptation"


def rows():
    data = [
        r
        for name in ("first", "second")
        for r in json.loads((STORE / f"{name}.json").read_text(encoding="utf8"))
    ]
    withheld = {r["speaker"] for r in data if r["split"] != "train"}
    reserved = {r["sha"] for r in data if r["split"] != "train"}
    result = []
    for r in data:
        if (
            r["split"] != "train"
            or r["lang"] != "ml"
            or r["speaker"] in withheld
            or r["sha"] in reserved
        ):
            continue
        text = unicodedata.normalize("NFC", r["refs"][0])
        text = " ".join(re.sub(r"[{}\u200c\u200d]", "", text).split())
        if (
            1.5 <= r["seconds"] <= 6.5
            and 8 <= len(text) / r["seconds"] <= 25
            and len(text) < 100
            and re.search("[ഀ-ൿ]", text)
        ):
            result.append((r, text))
            reserved.add(r["sha"])
    random.Random(2026).shuffle(result)
    return result


def stable_activations(net):
    inference_activations(net)
    # The backend's no-k2 inference fallback takes exp() before clipping.
    # Softplus gives the same function with a finite derivative for large x.
    from zipvoice.models.modules.scaling import ActivationDropoutAndLinear

    for layer in net.modules():
        if isinstance(layer, ActivationDropoutAndLinear):

            def project(x, layer=layer):
                offset, bias = (
                    (4.0, 0.035)
                    if layer.activation == "SwooshL"
                    else (1.0, 0.313261687)
                )
                return F.linear(
                    F.softplus(x - offset) - 0.08 * x - bias, layer.weight, layer.bias
                )

            layer.forward = project


def train(steps, batch, device):
    if steps < 1 or batch < 1:
        raise ValueError("Steps and batch size must be positive")
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Cloner("dh", device)
    net = model.net.requires_grad_(False)
    stable_activations(net)
    vocab = model.tok.token2id
    allowed = sorted(i for c, i in vocab.items() if len(c) == 1 and "ഀ" <= c <= "ൿ")
    selected = torch.tensor(allowed, device=device)
    base = net.embed.weight
    spread = base[selected].std().item()
    delta = torch.nn.Parameter(torch.zeros_like(base[selected]))
    opt = torch.optim.Adam([delta], lr=spread * 0.013, eps=1e-9)
    pool = rows()
    if not pool:
        raise RuntimeError("No training data")
    examples = pool[: batch * steps]
    print(
        "training",
        len(examples),
        len({r["speaker"] for r, _ in examples}),
        "speakers",
        round(sum(r["seconds"] for r, _ in examples)),
        "s",
        len(allowed),
        "tokens",
        spread,
        flush=True,
    )
    OUT.mkdir(exist_ok=True)
    seen = torch.zeros(len(base), device=device)
    for step in range(1, steps + 1):
        clips = []
        labels = []
        for j in range(batch):
            r, text = pool[((step - 1) * batch + j) % len(pool)]
            x = audio(STORE / (r["id"] + ".wav"))
            clips.append(x * (0.1 / x.square().mean().sqrt().clamp_min(1e-6)))
            labels.append(model.tok.texts_to_token_ids([text])[0])
        with torch.no_grad():
            lengths = torch.tensor([len(x) // 256 + 1 for x in clips], device=device)
            n = int(lengths.max())
            signal = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True).to(device)
            feat = model.vocoder.feature_extractor(signal).transpose(1, 2) * 0.1
            pos = torch.arange(n, device=device)[None, :]
            padded = pos >= lengths[:, None]
            feat = feat.masked_fill(padded[:, :, None], 0)
            size = torch.tensor(list(map(len, labels)), device=device)
            ids = torch.tensor(
                [s + [net.pad_id] * (100 - len(s)) for s in labels], device=device
            )
            seen.scatter_add_(
                0, ids.flatten(), torch.ones_like(ids.flatten(), dtype=torch.float32)
            )
            indices = (pos * size[:, None] // lengths[:, None]).clamp_max(99)
            mask = torch.arange(100, device=device)[None, :] >= size[:, None]
            noise = torch.randn_like(feat)
            t = torch.rand((batch, 1, 1), device=device) * 0.78 + 0.08
            prompt = (
                pos < lengths[:, None] * torch.rand((batch, 1), device=device) * 0.28
            )
            cond = feat * prompt[:, :, None]
            xt = t * feat + (1 - t) * noise
        opt.zero_grad(set_to_none=True)
        weights = base.index_copy(0, selected, base[selected] + delta)
        encoded = net.text_encoder(
            x=F.embedding(ids, weights), t=None, padding_mask=mask
        )
        text_features = encoded.gather(
            1, indices[:, :, None].expand(-1, -1, encoded.shape[-1])
        )
        prediction = net.forward_fm_decoder(t, xt, text_features, cond, padded)
        loss = (prediction - (feat - noise)).square()[~(padded | prompt)].mean()
        loss = loss + 0.001 * (delta / spread).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 1.0, error_if_nonfinite=True)
        opt.step()
        if step in (1, 8, 24, 48, 96, steps) or step % 128 == 0:
            print(
                step,
                loss.item(),
                delta.detach().std().item() / spread,
                torch.cuda.max_memory_allocated() / 1e6,
                flush=True,
            )
            valid = seen[selected] >= 8
            save_file(
                {"ids": selected[valid].cpu(), "delta": delta.detach()[valid].cpu()},
                OUT / f"full-ml-{step}.safetensors",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=384)
    p.add_argument("--batch", type=int, default=3)
    args = p.parse_args()
    train(args.steps, args.batch, "cuda")
