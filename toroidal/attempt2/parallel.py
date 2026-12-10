"""Concurrent CUDA streams with independent model, optimizer, and graph state."""

import torch

from .train import make_optimizer, optimizer_updates, StepEngine


class StreamGroup:
    def __init__(self, models, settings, rate, data, device):
        self.engines = [StepEngine(model, make_optimizer(model, settings, rate, device),
                                   data, device, "graph") for model in models]
        self.streams = [torch.cuda.Stream(device=device) for _ in models]
        self.device = device

    def run(self, indices):
        current = torch.cuda.current_stream(self.device)
        results = []
        for i, (engine, stream) in enumerate(zip(self.engines, self.streams, strict=True)):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                results.append(engine.run(indices[:, i]))
        for stream, result in zip(self.streams, results, strict=True):
            current.wait_stream(stream)
            result.record_stream(current)
        return torch.stack(results, dim=1)

    def updates_completed(self):
        updates = {optimizer_updates(engine.optimizer) for engine in self.engines}
        if len(updates) != 1:
            raise RuntimeError("Concurrent Adam instances disagree on update count")
        return updates.pop()
