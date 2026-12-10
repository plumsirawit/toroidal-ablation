"""Reproducible categorical benchmark and group-disjoint ordered pair splits."""

from itertools import product
import hashlib

import numpy as np
import torch


CLASSES = {"B-add": (9, 9, 9), "B-nc": (9, 9, 25)}
OFFSETS = {"B-add": (4, 4, 4), "B-nc": (4, 4, 12)}
FIT_SPLITS = ("train", "validation")


def vocabulary(seed):
    lattice = np.asarray(list(product(range(-2, 3), repeat=3)), dtype=np.int64)
    return lattice[np.random.default_rng(seed).permutation(len(lattice))]


def labels(tokens, pairs, task):
    a,b = tokens[pairs[:, 0]].T, tokens[pairs[:, 1]].T
    target = a+b
    if task == "B-nc":
        target[2] += a[0]*b[1]-a[1]*b[0]
    return target.T + OFFSETS[task]


def split_pairs(tokens, seed):
    first, second = np.triu_indices(len(tokens))
    groups = np.column_stack((first, second))
    shuffled = np.random.default_rng(seed).permutation(len(groups))
    reverse = groups[:, ::-1]
    both = np.concatenate((groups, reverse))
    values = {task: labels(tokens, both, task).reshape(2, len(groups), 3) for task in CLASSES}
    missing = {(task, j, k) for task, components in CLASSES.items()
               for j, size in enumerate(components) for k in range(size)}
    coverage = []
    for i in shuffled:
        if not missing:
            break
        member = {(task,j,int(value)) for task,array in values.items() for direction in array[:, i]
                  for j,value in enumerate(direction)}
        if member & missing:
            missing -= member
            coverage.append(int(i))
    if missing:
        raise ValueError(f"Training class coverage is impossible for {missing}")
    left = shuffled[~np.isin(shuffled, coverage)]
    sizes = np.where(first == second, 1, 2)
    train_limit = round(.65 * len(tokens)**2)
    validation_limit = round(.175 * len(tokens)**2)
    train_end = int(np.searchsorted(np.cumsum(sizes[left]), train_limit-sizes[coverage].sum(), side="right"))
    validation_size = int(np.searchsorted(np.cumsum(sizes[left[train_end:]]), validation_limit, side="right"))
    validation_end = train_end + validation_size
    positions = {"train": np.concatenate((coverage, left[:train_end])), "validation": left[train_end:validation_end],
                 "test": left[validation_end:]}
    result = {}
    for name, idx in positions.items():
        pairs = groups[idx]
        result[name] = np.concatenate((pairs, pairs[pairs[:,0] != pairs[:,1], ::-1]))
    return result, groups[coverage]


def hashes(arrays):
    return {key: hashlib.sha256(np.ascontiguousarray(value, dtype="<i8").tobytes()).hexdigest()
            for key,value in arrays.items()}


def fit_data(root, task, device):
    return {name: load_partition(root, name, task, device) for name in FIT_SPLITS}


def load_partition(root, name, task, device):
    with np.load(root/"data"/f"{name}.npz") as archive:
        return (torch.as_tensor(archive["pairs"], device=device),
                torch.as_tensor(archive[task], device=device))


def make_dataset(root, config, include_test):
    tokens = vocabulary(config["vocabulary_seed"])
    splits, coverage = split_pairs(tokens, config["split_seed"])
    directory = root/"data"
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory/"vocabulary.npy", tokens)
    np.save(directory/"coverage.npy", coverage)
    rng = np.random.default_rng(config["probe_seed"])
    choices = {}
    for name,pairs in splits.items():
        if name == "test" and not include_test:
            continue
        outputs = {task: labels(tokens,pairs,task) for task in CLASSES}
        values = {"pairs":pairs, **outputs}
        np.savez_compressed(directory/f"{name}.npz", **values)
        choices[name] = {"size": len(pairs), "hashes": hashes(values),
                         "class_frequencies": {task: [np.bincount(y[:,j],minlength=n).tolist()
                                                      for j,n in enumerate(CLASSES[task])]
                                               for task,y in outputs.items()}}
    probes = {name: rng.choice(len(splits[name]),config["probe_pairs"],replace=False).tolist() for name in FIT_SPLITS}
    token_ids = rng.permutation(len(tokens))
    return {"vocabulary_hash":hashes({"vocabulary":tokens})["vocabulary"], "coverage_groups":len(coverage),
            "coverage_hash":hashes({"groups":coverage})["groups"], "partitions":choices, "probe_pairs":probes,
            "probe_tokens":{"fit":token_ids[:90].tolist(), "held_out":token_ids[90:].tolist()}}
