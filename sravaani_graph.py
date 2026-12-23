"""Optional single-stream CUDA replay for SraVaani 1.0 Live benchmarks."""

import torch


class CapturedEncoder(torch.nn.Module):
    """Replay full chunks only. The wrapper sends variable lengths at the end."""

    def __init__(self, encoder, frames):
        super().__init__()
        self.encoder = encoder
        self.frames = frames
        self.graph = None

    def forward(self, *args):
        if args[0].size(-1) != self.frames:
            return self.encoder(*args)
        if self.graph is None:
            self.static = [x.contiguous().clone() for x in args]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.encoder(*self.static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.outputs = self.encoder(*self.static)
            self.graph = graph
        for dst, x in zip(self.static, args):
            dst.copy_(x)
        self.graph.replay()
        # The decoder and stream cache must own their results across replays.
        return tuple(y.clone() for y in self.outputs)
