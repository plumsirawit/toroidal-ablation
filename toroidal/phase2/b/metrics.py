"""Task metrics and coordinate diagnostics using fixed train/validation probes."""

import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def evaluate(model, data, use_bracket=True, detailed=False):
    pairs, labels = data
    total = len(pairs)
    predictions, losses, margins = [], [], []
    for x,y in zip(pairs.split(2048),labels.split(2048),strict=True):
        logits = model(x, use_bracket)
        predictions.append(torch.stack([z.argmax(dim=-1) for z in logits], dim=1))
        losses.append(torch.stack([F.cross_entropy(z,y[:,j],reduction="none") for j,z in enumerate(logits)], dim=1))
        margin = []
        for j,z in enumerate(logits):
            correctness = z.gather(1,y[:,j,None]).squeeze(1)
            rivals = z.scatter(1,y[:,j,None],-torch.inf).max(dim=1).values
            margin.append(correctness-rivals)
        margins.append(torch.stack(margin,dim=1))
    prediction = torch.cat(predictions)
    loss = torch.cat(losses)
    margin = torch.cat(margins)
    correct = prediction == labels
    joint = correct.all(dim=1)
    result = {"loss":loss.mean().item(), "component_loss":loss.mean(dim=0).tolist(),
              "accuracy":joint.float().mean().item(),
              "component_accuracy":correct.float().mean(dim=0).tolist(),
              "margin_mean":margin.mean().item(),"component_margin":margin.mean(dim=0).tolist()}
    if detailed:
        table = torch.empty(125**2,device=pairs.device,dtype=torch.long)
        table[pairs[:,0]*125+pairs[:,1]] = torch.arange(total,device=pairs.device)
        reverse = table[pairs[:,1]*125+pairs[:,0]]
        sensitive = (labels != labels[reverse]).any(dim=1)
        count = int(sensitive.sum())
        result.update(reversal_sensitive_count=count,
                      reversal_joint_accuracy=joint[sensitive].float().mean().item() if count else None,
                      reversal_both_orientations_correct=(joint & joint[reverse])[sensitive].float().mean().item() if count else None,
                      per_class_margin=[[
                          margin[labels[:,j]==cls,j].mean().item() if (labels[:,j]==cls).any() else None
                          for cls in range(len(model.heads[j].bias))] for j in range(3)])
    return result


def vector_summary(values):
    return {"coordinate_mean":values.mean(dim=0).tolist(), "coordinate_rms":values.square().mean(dim=0).sqrt().tolist(),
            "coordinate_min":values.amin(dim=0).tolist(), "coordinate_max":values.amax(dim=0).tolist(),
            "max_norm":values.norm(dim=-1).max().item()}


def rms(values):
    return values.square().mean().sqrt().item()


def phase_traces(model, pairs):
    group = model.group
    a,b = model.left(pairs[:,0]), model.right(pairs[:,1])
    state = group.product(a,b)
    z = 2*group.rank if group.rank else model.group.dimensions-1
    states = [state]
    terms = [{"bilinear_central_rms":rms(.5*group.central_bracket(a,b)),
              "additive_central_rms":rms((a+b)[:,z])}]
    for block in model.blocks:
        correction = block.output(F.relu(block.input(state)))
        terms.append({"bilinear_central_rms":rms(.5*group.central_bracket(state,correction)),
                      "additive_central_rms":rms(correction[:,z])})
        state = group.product(state,correction)
        states.append(state)
    return states, terms


def jacobian_spectrum(model, initial):
    def processor(state):
        for block in model.blocks:
            correction=block.output(F.relu(block.input(state)))
            state=model.group.product(state,correction)
        return state

    matrices=torch.func.vmap(torch.func.jacrev(processor))(initial)
    values=torch.linalg.svdvals(matrices)
    middle=values.sort(dim=0).values[(len(values)-1)//2]
    return {"median":middle.tolist(), "max":values.amax(dim=0).tolist(),
            "min":values.amin(dim=0).tolist(), "per_probe":values.tolist()}


def adam_trace(model, optimizer, spec, config):
    groups = optimizer.adam.param_groups
    output = []
    for group in groups:
        states = [optimizer.adam.state[p] for p in group["params"] if p in optimizer.adam.state]
        if not states:
            output.append({"basis":group["basis"],"step":0,"exp_avg_norm":0.,"exp_avg_sq_norm":0.})
            continue
        t = int(states[0]["step"].item())
        output.append({"basis":group["basis"],"step":t,
                       "exp_avg_norm":math.sqrt(sum(s["exp_avg"].square().sum().item() for s in states)),
                       "exp_avg_sq_norm":math.sqrt(sum(s["exp_avg_sq"].square().sum().item() for s in states))})
    updates = []
    for p,coordinate in zip(groups[1]["params"],model.tables,strict=True):
        s = optimizer.adam.state.get(p)
        if not s:
            updates.append({"algebra_rms":0., "coordinate_rms":0., "central_algebra_rms":0., "central_coordinate_rms":0.})
            continue
        t = int(s["step"].item())
        beta1,beta2=config["betas"]
        u = -config["lr"]*(s["exp_avg"]/(1-beta1**t))/(
            (s["exp_avg_sq"]/(1-beta2**t)).sqrt()+config["eps"])
        delta = coordinate-model.group.product(coordinate,-u)
        z = 2*model.group.rank if model.group.rank else spec["d"]-1
        updates.append({"algebra_rms":rms(u), "coordinate_rms":rms(delta),
                        "central_algebra_rms":rms(u[:,z]), "central_coordinate_rms":rms(delta[:,z])})
    return output, updates


def diagnostic(model, optimizer, data, probe_ids, spec, config):
    out = {}
    for name, indices in probe_ids.items():
        pairs,labels = data[name]
        idx = torch.as_tensor(indices,device=pairs.device)
        x,y = pairs[idx], labels[idx]
        with torch.no_grad():
            trace, terms = phase_traces(model,x)
            spectrum = jacobian_spectrum(model,trace[0])
            out[name] = {"activations":[vector_summary(a) for a in trace], "terms":terms, "jacobian":spectrum}
        grad = torch.autograd.grad(
            torch.stack([F.cross_entropy(z,y[:,j]) for j,z in enumerate(model(x))]).mean(),model.tables)
        out[name]["embedding_gradients"] = [
            {"coordinates":vector_summary(g.detach()),
             "algebra":vector_summary(model.group.left_gradient(p.detach(),g.detach()))}
            for p,g in zip(model.tables,grad,strict=True)]
    with torch.no_grad():
        out["embeddings"] = [vector_summary(p) for p in model.tables]
        out["adam"],out["embedding_update"] = adam_trace(model,optimizer,spec,config)
    return out
