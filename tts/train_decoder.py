"""Fit the DhVaani decoder on pairs of distinct Malayalam clips by one speaker."""

import argparse
import random
from collections import defaultdict

import torch
from safetensors.torch import save_file


def pairs(samples):
    groups = defaultdict(list)
    for r, text in samples:
        if r["seconds"] <= 3.6:
            groups[r["speaker"]].append((r, text))
    examples = []
    for group in groups.values():
        for j, (r, text) in enumerate(group):
            others = [x for x in group if x[0]["sha"] != r["sha"] and x[1] != text]
            if others:
                examples.append((others[j % len(others)], (r, text)))
    random.Random(725).shuffle(examples)
    return examples


@torch.no_grad()
def features(model, examples):
    from .adapt import STORE
    from .engines import audio

    # Encode each prompt and continuation separately to avoid joining their audio.
    waves = []
    ids = []
    for row, text in examples:
        x = audio(STORE / (row["id"] + ".wav"))
        waves.append(x * (0.1 / x.square().mean().sqrt().clamp_min(1e-6)))
        ids.append(model.tok.texts_to_token_ids([text])[0])
    lengths = [len(x) // 256 + 1 for x in waves]
    x = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True).to(model.device)
    mel = model.vocoder.feature_extractor(x).transpose(1, 2) * 0.1
    return [mel[i, :n] for i, n in enumerate(lengths)], ids


@torch.no_grad()
def prepare(model, examples):
    from .fast_decoder import frame_indices

    mel, tokens = features(model, [item for pair in examples for item in pair])
    net = model.net
    dev = model.device
    ids = []
    mapping = []
    joined = []
    prefix = []
    for j in range(0, len(mel), 2):
        first, second = mel[j : j + 2]
        a, b = tokens[j : j + 2]
        ids.append(torch.tensor(a + b))
        mapping.append(
            torch.tensor(frame_indices(len(a), len(b), len(first), len(second), True))
        )
        joined.append(torch.cat((first, second)))
        prefix.append(len(first))

    def pad(items, value=0):
        return torch.nn.utils.rnn.pad_sequence(
            items, batch_first=True, padding_value=value
        ).to(dev)

    labels = pad(ids, net.pad_id)
    encoded = net.text_encoder(
        x=net.embed(labels), t=None, padding_mask=labels == net.pad_id
    )
    text = encoded.gather(
        1, pad(mapping).unsqueeze(-1).expand(-1, -1, encoded.shape[-1])
    )
    clean = pad(joined)
    pos = torch.arange(clean.shape[1], device=dev)[None, :]
    prompt = pos < torch.tensor(prefix, device=dev)[:, None]
    padding = pos >= torch.tensor(list(map(len, joined)), device=dev)[:, None]
    return clean, text, prompt, padding


def objective(prediction, noise, clean, t, valid):
    # The velocity residual also estimates the error of the clean mel spectrum.
    residual = prediction - (clean - noise)
    weight = valid.unsqueeze(-1).float()
    count = weight.sum(dim=1).clamp_min(1)
    error = residual * (1 - t)
    # Penalize drift in long-term spectral colour and frame-to-frame emphasis.
    colour = ((error * weight).sum(dim=1) / count).square().mean()
    envelope = error.mean(-1, keepdim=True)
    rhythm = ((envelope.square() * weight).sum(1) / count).mean()
    adjacent = weight[:, 1:] * weight[:, :-1]
    change = ((error.diff(dim=1).square() * adjacent).sum(1) / count).mean()
    fit = ((residual.square() * weight).sum(1) / count).mean()
    return fit + 0.25 * colour + 0.12 * rhythm + 0.04 * change


def train(steps, batch):
    from .adapt import OUT, rows, stable_activations
    from .engines import Cloner

    torch.manual_seed(725)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    pool = pairs(rows())
    if min(steps, batch) < 1 or steps * batch > len(pool):
        raise ValueError(
            f"Choose a positive batch and step count within {len(pool)} pairs"
        )
    pool = pool[: steps * batch]
    print(
        "pairs",
        len(pool),
        "speakers",
        len({p[0][0]["speaker"] for p in pool}),
        "unique clips",
        len({r["sha"] for p in pool for r, _ in p}),
        flush=True,
    )
    model = Cloner("dh", "cuda")
    net = model.net.requires_grad_(False)
    stable_activations(net)
    decoder = net.fm_decoder
    wi = decoder.in_proj.weight.requires_grad_(True)
    wo = decoder.out_proj.weight.requires_grad_(True)
    initial = wi.detach().clone(), wo.detach().clone()
    d = net.feat_dim
    assert wi.shape[1] == 3 * d
    opt = torch.optim.AdamW(
        [{"params": [wi], "lr": 0.000075}, {"params": [wo], "lr": 0.000025}],
        weight_decay=0.0,
    )
    OUT.mkdir(exist_ok=True)
    for step in range(1, steps + 1):
        clean, text, prompt, padding = prepare(
            model, pool[(step - 1) * batch : step * batch]
        )
        t = 0.04 + 0.8 * torch.rand((batch, 1, 1), device=model.device)
        noise = torch.randn_like(clean)
        condition = clean * prompt[:, :, None]
        prediction = net.forward_fm_decoder(
            t, clean * t + noise * (1 - t), text, condition, padding
        )
        loss = objective(prediction, noise, clean, t, ~(padding | prompt))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Never adapt the noise channels. Only text, speaker input and mel output.
        wi.grad[:, :d] = 0
        torch.nn.utils.clip_grad_norm_([wi, wo], 1.0, error_if_nonfinite=True)
        opt.step()
        if step in (1, 8, 24, 48, 80, steps):
            update = wi.detach() - initial[0]
            delta = {
                "text": update[:, d : 2 * d].contiguous(),
                "speaker": update[:, 2 * d :].contiguous(),
                "output": wo.detach() - initial[1],
            }
            print(
                step,
                round(loss.item(), 6),
                [round(x.std().item(), 7) for x in delta.values()],
                flush=True,
            )
            save_file(
                delta,
                OUT / f"decoder-{step}.safetensors",
                metadata={"format": "swara-dh-1", "steps": str(step)},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch", type=int, default=3)
    args = parser.parse_args()
    train(args.steps, args.batch)
