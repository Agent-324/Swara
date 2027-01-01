"""Time-share one GPU allocation between the serial ASR and synthesis steps.

Used only by the single-input Modal worker. Capture ASR graphs only after
binding the slab. Never overlap models or hold activations across a switch.
"""

import torch


def layout(tensors):
    offsets = []
    size = 0
    for tensor in tensors:
        if tensor.is_contiguous() and tensor.nbytes >= 128 * 1024:
            offsets.append((size, tensor))
            size += (tensor.nbytes + 255) // 256 * 256
    return size, offsets


class SharedWeights:
    def __init__(self, engine):
        self.active = None
        voice_size, voice = layout(engine.voice.net.parameters())
        candidates = (
            v
            for k, v in engine.asr.weights.items()
            if k.startswith("encoder.layers.") and k.endswith(".weight")
        )
        _, asr = layout(candidates)
        asr = [(offset, t) for offset, t in asr if offset + t.nbytes <= voice_size]
        if not asr or not voice:
            raise ValueError("No eligible weights")
        device = voice[0][1].device
        # Allocate and save both complete banks before changing any bindings.
        self.slab = torch.empty(voice_size, dtype=torch.uint8, device=device)
        self.images = {}
        for name, entries in (("voice", voice), ("asr", asr)):
            image = torch.zeros(
                voice_size,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=device.type == "cuda",
            )
            for offset, t in entries:
                if t.device != device:
                    raise ValueError("Expected one inference device")
                image[offset : offset + t.nbytes].copy_(
                    t.detach().view(torch.uint8).flatten(), non_blocking=True
                )
            self.images[name] = image
        if device.type == "cuda":
            torch.cuda.synchronize()
        with torch.no_grad():
            for offset, t in voice + asr:
                view = self.slab[offset : offset + t.nbytes].view(t.dtype).view(t.shape)
                t.set_(view)
        self.activate("asr")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def activate(self, name):
        if name != self.active:
            self.slab.copy_(self.images[name], non_blocking=True)
            self.active = name
