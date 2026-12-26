"""Replay ZipVoice's repeated flow decoder on a fixed, masked CUDA workspace."""

import torch


class FastDecoder:
    def __init__(self, decode, size=768):
        self.decode = decode
        self.size = size
        self.graph = None

    def __call__(self, **inputs):
        n = inputs["xt"].shape[1]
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


def accelerate(net):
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
    m = net.solver.model
    m.model_func = FastDecoder(m.model_func)
