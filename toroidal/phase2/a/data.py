"""Grouped categorical accumulation datasets."""
import hashlib
from itertools import combinations_with_replacement, permutations, product
from math import comb
import random

import numpy as np

TASKS = {"A-mod-1": (1, 5), "A-mod-2": (2, 5),
         "A-mod-3": (3, 5), "A-add-3": (3, 17)}


def unrank(index, vocabulary_size):
    """Unrank a multiset via its strictly increasing stars-and-bars indices."""
    group = []
    start = 0
    size = vocabulary_size + 3
    for remaining in (3, 2, 1, 0):
        for candidate in range(start, size - remaining):
            count = comb(size - candidate - 1, remaining)
            if index < count:
                group.append(candidate - len(group))
                start = candidate + 1
                break
            index -= count
        else:
            raise ValueError("Multiset rank is out of range")
    return tuple(group)


def make_data(rank):
    vectors = list(product(range(-2, 3), repeat=rank))
    random.Random(241211).shuffle(vectors)
    vocabulary = np.asarray(vectors, dtype="<i8")
    size = len(vocabulary)
    counts = (46, 12, 12) if rank == 1 else (10000, 2000, 2000)
    seed = 240612
    while True:
        rng = random.Random(seed)
        if rank == 1:
            groups = list(combinations_with_replacement(range(size), 4))
            rng.shuffle(groups)
        else:
            groups = [unrank(i, size) for i in
                      rng.sample(range(comb(size + 3, 4)), sum(counts))]
        train_sums = vocabulary[np.asarray(groups[:counts[0]])].sum(axis=1)
        modular_coverage = all(len(set(column)) == 5 for column in (train_sums % 5).T)
        ordinary_coverage = rank != 3 or all(len(set(column)) == 17 for column in train_sums.T)
        if modular_coverage and ordinary_coverage:
            break
        seed += 1

    splits = {}
    offset = 0
    for name, count in zip(("train", "validation", "test"), counts):
        selected = groups[offset:offset + count]
        ordered = []
        for group in selected:
            options = sorted(set(permutations(group)))
            order_rng = random.Random(f"{seed}/{rank}/{group}")
            limit = len(options) if rank == 1 else min(4, len(options))
            ordered.extend(order_rng.sample(options, limit))
        inputs = np.asarray(ordered, dtype="<i8")
        splits[name] = (inputs, vocabulary[inputs].sum(axis=1))
        offset += count
    return vocabulary, seed, splits


def labels(sums, classes):
    return (sums + 2) % 5 if classes == 5 else sums + 8


def digest(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        value = np.asarray(array, dtype="<i8")
        sha.update(np.asarray((value.ndim, *value.shape), dtype="<i8").tobytes())
        sha.update(value.tobytes())
    return sha.hexdigest()
