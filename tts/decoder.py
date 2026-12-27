"""Precompute DhVaani decoder weights and switch them in-place between turns."""

import torch
from safetensors import SafetensorError, safe_open

from .cases import ROOT

FOLDER = ROOT / "adaptation"


class DecoderWeights:
    def __init__(self, net):
        decoder = net.fm_decoder
        self.inputs = decoder.in_proj.weight
        self.outputs = decoder.out_proj.weight
        self.d = net.feat_dim
        if (
            self.inputs.shape != (self.outputs.shape[1], 3 * self.d)
            or self.outputs.shape[0] != self.d
        ):
            raise ValueError("Unsupported decoder dimensions")
        self.versions = {
            "base": (self.inputs.detach().clone(), self.outputs.detach().clone())
        }
        self.current = "base"

    def add(self, name, path, *, speaker, acoustic):
        if not (0 <= speaker <= 2 and 0 <= acoustic <= 2) or name in self.versions:
            raise ValueError("Unexpected decoder setting")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if (f.metadata() or {}).get("format") != "swara-dh-1" or set(f.keys()) != {
                "text",
                "speaker",
                "output",
            }:
                raise ValueError("Unsupported decoder checkpoint")
            wi, wo = self.versions["base"]
            d = self.d
            new = wi.clone()
            out = wo.clone()
            for field, dest, amount in (
                ("text", new[:, d : 2 * d], acoustic),
                ("speaker", new[:, 2 * d :], speaker),
                ("output", out, acoustic),
            ):
                change = f.get_tensor(field)
                if (
                    change.shape != dest.shape
                    or change.dtype != torch.float32
                    or not torch.isfinite(change).all()
                    or change.abs().max() > 0.05
                ):
                    raise ValueError("Invalid decoder update")
                dest.add_(change.to(dest), alpha=amount)
        self.versions[name] = new, out

    @torch.no_grad()
    def use(self, name):
        if name != self.current:
            wi, wo = self.versions[name]
            # CUDA graphs keep references to these allocations. Never rebind them.
            self.inputs.copy_(wi)
            self.outputs.copy_(wo)
            self.current = name


def load(net, *, strong=False):
    bank = DecoderWeights(net)
    if strong:
        bank.add("ml", FOLDER / "decoder-128.safetensors", speaker=0.35, acoustic=0.35)
        bank.add("other", FOLDER / "decoder-24.safetensors", speaker=1.0, acoustic=0.0)
    else:
        bank.add("ml", FOLDER / "decoder-24.safetensors", speaker=0.35, acoustic=0.35)
        bank.add("other", FOLDER / "decoder-24.safetensors", speaker=0.35, acoustic=0.0)
    return bank


def configure(model, *, strong=False):
    """Load the whole profile or leave the original decoder intact."""
    try:
        bank = load(model.net, strong=strong)
    except (OSError, SafetensorError, ValueError, KeyError):
        return False
    model.decoder_weights = bank
    return True
