"""Replay ZipVoice's repeated flow decoder on a fixed, masked CUDA workspace."""

import torch


class FastDecoder:
    def __init__(self, decode, size=768):
        self.decode = decode
        self.size = size
        self.graph = None

    def __call__(self, **inputs):
        n = inputs["padding_mask"].shape[1]
        if n > self.size:
            return self.decode(**inputs)
        if self.graph is None:
            self.buffers = {
                name: x.new_empty((x.shape[0], self.size, *x.shape[2:]))
                if x.ndim
                else x.clone()
                for name, x in inputs.items()
            }
        for name, x in inputs.items():
            buf = self.buffers[name]
            if x.ndim:
                buf[:, n:].fill_(name == "padding_mask")
                buf[:, :n].copy_(x)
            else:
                buf.copy_(x)
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.decode(**self.buffers)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.decode(**self.buffers)
        self.graph.replay()
        return self.output[:, :n]


def frame_indices(prompt, target, prefix, frames, separate):
    """Map acoustic frames to token positions for a single reference and turn."""
    if separate:
        return [i * prompt // prefix for i in range(prefix)] + [
            prompt + i * target // frames for i in range(frames)
        ]
    count = prompt + target
    total = prefix + frames
    # Original ZipVoice inference layout. Remainder frames use the final pad token.
    step = total // count
    return [i for i in range(count) for _ in range(step)] + [count] * (total % count)


class TextCondition:
    def __init__(self, net, use_graph):
        self.net = net

        def encode(**kw):
            return net.text_encoder(t=None, **kw)

        self.encode = FastDecoder(encode, 160) if use_graph else encode
        # The single-flight worker sets this for every turn, including after errors.
        self.separate = False
        self.malayalam = {}

    def __call__(self, tokens, features_lens, prompt_tokens, prompt_features_lens):
        prompt, target = prompt_tokens[0], tokens[0]
        if not prompt or not target:
            raise ValueError("No supported text tokens")
        if self.separate and self.malayalam:
            target = [self.malayalam.get(i, i) for i in target]
        device = features_lens.device
        ids = torch.tensor([prompt + target + [self.net.pad_id]], device=device)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, -1] = True
        embed = self.encode(x=self.net.embed(ids), padding_mask=mask)
        index = frame_indices(
            len(prompt),
            len(target),
            int(prompt_features_lens[0]),
            int(features_lens[0]),
            self.separate,
        )
        select = torch.tensor(index, device=device)
        return embed.index_select(1, select), mask.new_zeros((1, len(index)))


def inference_activations(net):
    from zipvoice.models.modules.scaling import SwooshL, SwooshR

    # Same activations without a CPU scalar upload on every layer.
    for layer in net.modules():
        if isinstance(layer, SwooshR):
            layer.forward = lambda x: (
                torch.logaddexp(x.new_zeros(()), x - 1.0) - 0.08 * x - 0.313261687
            )
        if isinstance(layer, SwooshL):
            layer.forward = lambda x: (
                torch.logaddexp(x.new_zeros(()), x - 4.0) - 0.08 * x - 0.035
            )


def accelerate(net):
    inference_activations(net)
    m = net.solver.model
    short = FastDecoder(m.model_func, 512)
    long = FastDecoder(m.model_func, 768)

    def replay(**inputs):
        decoder = short if inputs["xt"].shape[1] <= short.size else long
        return decoder(**inputs)

    m.model_func = replay
