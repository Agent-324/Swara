"""Small additive pronunciation weights, applied to target tokens only."""

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from .cases import ROOT

ADAPTER = ROOT / "adaptation/full-ml-8.safetensors"
STRENGTH = 0.5


def install(cloner, path, strength=1.0):
    data = load_file(str(path))
    ids, delta = data["ids"], data["delta"]
    vocab = cloner.tok.token2id
    allowed = {
        idx for token, idx in vocab.items() if len(token) == 1 and "ഀ" <= token <= "ൿ"
    }
    layer = cloner.net.embed
    if (
        ids.dtype != torch.long
        or ids.ndim != 1
        or not ids.numel()
        or ids.min() < 0
        or ids.max() >= cloner.tok.vocab_size
        or not delta.is_floating_point()
        or len(set(ids.tolist())) != len(ids)
        or not set(ids.tolist()) <= allowed
        or delta.shape != (len(ids), layer.embedding_dim)
        or not torch.isfinite(delta).all()
        or delta.abs().max() > 3
        or not 0 <= strength <= 2
    ):
        raise ValueError("Invalid Malayalam token adapter")
    base = layer.weight.detach()[: cloner.tok.vocab_size]
    rows = base.index_select(0, ids.to(base.device)) + strength * delta.to(base)
    cloner.net.embed = torch.nn.Embedding.from_pretrained(torch.cat((base, rows)))
    return {idx: len(base) + j for j, idx in enumerate(ids.tolist())}


def configure(cloner):
    # A missing or incompatible local experiment must not take down playback.
    try:
        mapping = install(cloner, ADAPTER, STRENGTH)
    except (OSError, SafetensorError, ValueError, KeyError):
        mapping = {}
    cloner.net.forward_text_inference_gt_duration.malayalam = mapping
    return bool(mapping)
