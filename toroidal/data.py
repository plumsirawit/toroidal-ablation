"""Synthetic operand pairs and a shared, leakage-resistant split."""

import hashlib
import json
import random

import torch


TASKS = {"modular": 97, "integer": 193}


def make_split(seed: int) -> dict[str, list[int]]:
    """Keep both operand orders together and guarantee training class coverage."""
    rng = random.Random(seed)
    groups = {total: [] for total in range(193)}
    for a in range(97):
        for b in range(a, 97):
            groups[a + b].append((a, b))

    train, remaining = [], []
    for group in groups.values():
        train.append(rng.choice(group))
        group.remove(train[-1])
        remaining.extend(group)
    rng.shuffle(remaining)
    train_end = round(0.65 * (len(train) + len(remaining))) - len(train)
    validation_end = train_end + round(0.175 * (len(train) + len(remaining)))

    def ordered_ids(pairs):
        ids = []
        for a, b in pairs:
            ids.append(97 * a + b)
            if a != b:
                ids.append(97 * b + a)
        return sorted(ids)

    return {
        "train": ordered_ids(train + remaining[:train_end]),
        "validation": ordered_ids(remaining[train_end:validation_end]),
        "test": ordered_ids(remaining[validation_end:]),
    }


def split_digest(split: dict[str, list[int]]) -> str:
    return hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()


def examples(ids: list[int], task: str, device: torch.device):
    indices = torch.tensor(ids, dtype=torch.long, device=device)
    a, b = indices.div(97, rounding_mode="floor"), indices.remainder(97)
    total = a + b
    labels = total.remainder(97) if task == "modular" else total
    return torch.stack((a, b), dim=-1), labels
