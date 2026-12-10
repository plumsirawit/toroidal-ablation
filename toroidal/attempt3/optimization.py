"""Integer draws and conditionally marginalized categorical Adam updates."""

import torch
from torch import nn
import torch.nn.functional as F

from toroidal.attempt2.train import make_optimizer
from toroidal.model import periodic_features
from .model import conditional_losses


def log_probs(logits):
    return F.log_softmax(logits, dim=-1)


def sampled_triple(logits, uniforms):
    # Use double only for inverse-CDF comparisons of the FP32 probabilities.
    probabilities = torch.stack([log_probs(a.detach()).exp() for a in logits])
    cdf = probabilities.to(torch.float64).cumsum(dim=-1)[..., :-1]
    return (uniforms[:, None] >= cdf).sum(dim=-1) - 4


def conditional_objective(logits, losses, temperature):
    logp = log_probs(logits)
    p = logp.exp()
    loss = p @ losses.detach()
    entropy = -(p * logp).sum()
    return loss - temperature * entropy


class DegreeSelection(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.alpha = nn.ParameterList(nn.Parameter(torch.zeros(9, device=device)) for _ in range(3))
        self.optimizers = [make_optimizer(nn.ParameterList([p]), config["optimizer"],
                                          config["search"]["lr"], device) for p in self.alpha]

    @torch.no_grad()
    def describe(self):
        logits = torch.stack(list(self.alpha))
        logp = log_probs(logits)
        p = logp.exp()
        choices = (logits.argmax(dim=-1) - 4).tolist()
        return {"logits": logits.tolist(), "probabilities": p.tolist(),
                "entropy": (-(p * logp).sum(dim=-1)).tolist(), "map_degrees": choices}


def stochastic_update(model, backbone, selector, pairs, labels, uniforms, layer, temperature):
    degrees = sampled_triple(selector.alpha, uniforms)
    backbone.zero_grad(set_to_none=True)
    states = model.states(model.embed(pairs), degrees)
    loss = F.cross_entropy(model.decoder(periodic_features(states[-1], 1)), labels)
    loss.backward()
    backbone_norm = torch.stack(torch._foreach_norm([p.grad for p in model.parameters()])).norm()
    if layer >= 0:
        losses = conditional_losses(model, states, degrees, layer, labels)
        objective = conditional_objective(selector.alpha[layer], losses, temperature)
        degree_optimizer = selector.optimizers[layer]
        degree_optimizer.zero_grad(set_to_none=True)
        objective.backward()
        alpha_norm = selector.alpha[layer].grad.norm()
        degree_optimizer.step()
    else:
        losses = loss.detach().new_zeros(9)
        objective = loss.detach()
        alpha_norm = loss.detach().new_zeros(())
    backbone.step()
    return torch.cat((degrees.to(loss.dtype), loss.detach().view(1), backbone_norm.view(1),
                      alpha_norm.view(1), objective.detach().view(1), losses))


class SearchEngine:
    """One captured graph per schedule branch, with mutable batch/draw inputs."""

    def __init__(self, model, backbone, selector, data, device, mode):
        self.model, self.backbone, self.selector = model, backbone, selector
        self.data, self.device, self.mode = data, device, mode
        self.graphs, self.seen = {}, set()

    def update(self, rows, u, layer, t):
        x, y = self.data
        return stochastic_update(self.model, self.backbone, self.selector, x[rows], y[rows], u, layer, t)

    def run_step(self, rows, u, layer, t):
        if self.mode == "eager" or layer not in self.seen:
            self.seen.add(layer)
            return self.update(rows, u, layer, t)
        if layer not in self.graphs:
            indices, draws, temp = (value.clone() for value in (rows, u, t))
            stream = torch.cuda.Stream(device=self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.update(indices, draws, layer, temp)
            self.graphs[layer] = (graph, stream, indices, draws, temp, result)
        graph, _, indices, draws, temp, result = self.graphs[layer]
        indices.copy_(rows)
        draws.copy_(u)
        temp.copy_(t)
        graph.replay()
        return result.clone()
