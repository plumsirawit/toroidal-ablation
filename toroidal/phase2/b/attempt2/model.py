"""The original Branch B backbone with separately routed forward/Adam factors."""

import torch
import torch.nn.functional as F

from toroidal.phase2.b.group import GROUPS
from toroidal.phase2.b.model import GroupNet
from toroidal.phase2.b.optimization import IntrinsicAdam


FACTORS = {"B00":(0,0),"B10":(1,0),"B01":(0,1),"B11":(1,1)}


class FactorialNet(GroupNet):
    def __init__(self, spec):
        super().__init__("H3xR2" if spec["F"] else "R5",spec["width"],spec["depth"],spec["classes"],spec["seed"])
        self.forward_factor = spec["F"]

    def trace(self, pairs, fusion=True, residual=True):
        a,b = self.left(pairs[:,0]),self.right(pairs[:,1])
        state = self.group.product(a,b,fusion)
        states,inputs,right = [state],[a],[b]
        for block in self.blocks:
            correction = block.output(F.relu(block.input(state)))
            inputs.append(state)
            right.append(correction)
            state = self.group.product(state,correction,residual)
            states.append(state)
        return states,inputs,right

    def intervene(self, pairs, fusion, residual):
        state = self.trace(pairs,fusion,residual)[0][-1]
        return tuple(head(state) for head in self.heads)


class FactorialAdam(IntrinsicAdam):
    def __init__(self, model, optimizer_factor, cfg, device, geometry=None):
        self.model = model
        self.use_tangent = bool(optimizer_factor)
        self.geometry = geometry if geometry is not None else GROUPS["H3xR2" if optimizer_factor else "R5"]
        self.increments = tuple(torch.nn.Parameter(torch.zeros_like(t)) for t in model.tables) if self.use_tangent else ()
        real = [p for name,p in model.named_parameters() if name not in ("left.weight","right.weight")]
        groups = [{"params":real,"basis":"real"},
                  {"params":self.increments if self.use_tangent else model.tables,
                   "basis":"left_trivialized" if self.use_tangent else "coordinates"}]
        options = {"capturable":True,"fused":True} if device.type=="cuda" else {"foreach":True}
        self.adam = torch.optim.Adam(groups,lr=cfg["lr"],betas=tuple(cfg["betas"]),
                                     eps=cfg["eps"],weight_decay=0.,**options)
