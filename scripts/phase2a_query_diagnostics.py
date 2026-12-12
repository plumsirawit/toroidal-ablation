"""Fixed validation probes of query, attention and local sensitivity."""
from math import pi, sqrt

import torch
from torch.nn import functional as F


def per_class_geometry(query, target, k):
    """Average within-class dispersion and pairwise class-centroid separation."""
    rows = []
    d = query.shape[-1]
    phase = query[:, d - k:]
    euclidean = query[:, :d - k]
    real_width = euclidean.shape[-1]
    circle = torch.stack(((2 * pi * phase).cos(), (2 * pi * phase).sin()), dim=-1)
    for component, labels in enumerate(target.T):
        real_centres, phase_centres = [], []
        real_dispersion, phase_dispersion, support = [], [], []
        for label in labels.unique(sorted=True):
            group = labels == label
            support.append((int(label), int(group.sum())))
            if real_width:
                values = euclidean[group]
                centre = values.mean(dim=0)
                real_centres.append(centre)
                real_dispersion.append((values - centre).square().mean().sqrt().item())
            if k:
                centre = circle[group].mean(dim=0)
                phase_centres.append(centre.flatten())
                phase_dispersion.append((1 - centre.norm(dim=-1)).mean().item())
        real_separation = torch.pdist(torch.stack(real_centres)) if len(real_centres) > 1 else None
        phase_separation = torch.pdist(torch.stack(phase_centres)) if len(phase_centres) > 1 else None
        rows.append(dict(component=component, class_support=support,
                         real_within_class_rms=sum(real_dispersion) / len(support) if real_width else None,
                         mean_real_centroid_distance=real_separation.mean().item() if real_separation is not None else None,
                         phase_circular_dispersion=sum(phase_dispersion) / len(support) if k else None,
                         mean_phase_chord_centroid_distance=phase_separation.mean().item()
                         if phase_separation is not None else None))
    return rows


def query_probe(model, inputs, target):
    with torch.no_grad():
        initial = model.embed(inputs)
        z = initial
        query = [per_class_geometry(z[:, -1], target, model.k)]
        attention = []
        for block in model.blocks:
            features = model.features(z)
            normalized = F.layer_norm(features, (features.shape[-1],))
            q, k, _ = block.qkv(normalized).reshape(len(inputs), z.shape[1], 3, 4, 8).unbind(dim=2)
            scores = torch.einsum("bhd,bthd->bht", q[:, -1], k) / sqrt(8)
            attention.append(scores.softmax(dim=-1).mean(dim=0).tolist())
            z = block(z, model.features, None)
            query.append(per_class_geometry(z[:, -1], target, model.k))
        normal_logits = model(inputs)
        permuted = model(inputs.flip(1))
        order_delta = (normal_logits - permuted).abs().mean().item()
        order_agreement = (normal_logits.argmax(-1) == permuted.argmax(-1)).all(dim=-1).float().mean().item()
    lift = initial[:16].detach().requires_grad_()
    final = model.features(model.encode(lift)[:, -1])
    logits = torch.stack([head(final) for head in model.heads], dim=1)
    gold = target[:len(lift), :, None]
    truth = logits.gather(-1, gold).squeeze(-1)
    runner_up = logits.scatter(-1, gold, -torch.inf).amax(dim=-1)
    gradient, = torch.autograd.grad((truth - runner_up).mean(dim=-1).sum(), lift)
    norms = gradient.flatten(1).norm(dim=-1)
    return dict(query_by_layer=query, mean_query_attention_by_block_head_position=attention,
                operand_reversal_mean_absolute_logit_change=order_delta,
                operand_reversal_joint_agreement=order_agreement,
                mean_margin_jacobian_norm=norms.mean().item(), max_margin_jacobian_norm=norms.max().item())
