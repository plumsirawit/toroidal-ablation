"""Dense Adam moments in the fixed basis, applied via native group multiplication."""

import torch

from toroidal.attempt2.train import StepEngine
from .model import loss_for


class IntrinsicAdam:
    def __init__(self, model, config, device, force_tangent=False):
        self.model = model
        self.geometry = model.group
        self.use_tangent = bool(model.group.rank) or force_tangent
        self.increments = tuple(torch.nn.Parameter(torch.zeros_like(table)) for table in model.tables) if self.use_tangent else ()
        real = [p for name, p in model.named_parameters() if name not in ("left.weight", "right.weight")]
        embedding_parameters = self.increments if self.use_tangent else model.tables
        groups = [{"params": real, "basis": "real"},
                  {"params": embedding_parameters, "basis": "left_trivialized"}]
        options = {"fused": True, "capturable": True} if device.type == "cuda" else {"foreach": True}
        self.adam = torch.optim.Adam(groups, lr=config["lr"], betas=tuple(config["betas"]),
                                     eps=config["eps"], weight_decay=0., **options)

    def zero_grad(self):
        self.model.zero_grad(set_to_none=True)
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self):
        # In the nonabelian groups the Adam parameters are temporary increments
        # reset to zero. Persistent embedding coordinates never enter Adam.
        for table, increment in zip(self.model.tables, self.increments):
            increment.zero_()
            increment.grad = self.geometry.left_gradient(table, table.grad)
        self.adam.step()
        for table, increment in zip(self.model.tables, self.increments):
            table.copy_(self.geometry.product(table, self.geometry.exp(increment)))

    def state_dict(self):
        return self.adam.state_dict()

    def load_state_dict(self, state):
        self.adam.load_state_dict(state)


def update(model, optimizer, data, batch):
    optimizer.zero_grad()
    pairs, labels = data
    loss = loss_for(model(pairs[batch]), labels[batch])
    loss.backward()
    gradient_norms = torch.stack(torch._foreach_norm([p.grad for p in model.parameters()]))
    optimizer.step()
    return torch.stack((loss.detach(), gradient_norms.norm()))


class Engine(StepEngine):
    def eager(self, indices):
        return torch.stack([update(self.model, self.optimizer, self.data, row) for row in indices])
