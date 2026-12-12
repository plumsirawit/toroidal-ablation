"""Character and real Fourier probes of validation-tranche token embeddings."""
import itertools

import numpy as np
import torch

from scripts.phase2a_query_diagnostics import query_probe
from toroidal.phase2.a.study import atomic, load_data, read_json, sha256, write_json
from toroidal.phase2.a.train import new_model


def rank_mod_5(frequencies, rank):
    matrix = np.array(frequencies, dtype=np.int64).reshape(-1, rank) % 5
    pivot = 0
    for column in range(rank):
        candidates = np.flatnonzero(matrix[pivot:, column])
        if not candidates.size:
            continue
        selected = pivot + candidates[0]
        matrix[[pivot, selected]] = matrix[[selected, pivot]]
        matrix[pivot] = (matrix[pivot] * pow(int(matrix[pivot, column]), -1, 5)) % 5
        for row in range(pivot + 1, len(matrix)):
            matrix[row] = (matrix[row] - matrix[row, column] * matrix[pivot]) % 5
        pivot += 1
    return pivot


def spectra(columns, orders, rank):
    # The last input axis lists token IDs in canonical residue order.
    sampled = np.moveaxis(columns[..., orders], -2, 0)
    axes = tuple(range(-rank, 0))
    return (np.fft.fftn(sampled.reshape(*sampled.shape[:-1], *((5,) * rank)), axes=axes)
            .reshape(*sampled.shape[:-1], -1)[..., 1:] / (5 ** rank))


def spectral_probe(token, vocabulary, k):
    d = token.shape[1]
    rank = vocabulary.shape[1]
    canonical = np.ravel_multi_index((vocabulary % 5).T, (5,) * rank)
    order = np.argsort(canonical)
    rng = np.random.default_rng(241216)
    permutations = np.stack([rng.permutation(order) for _ in range(256)])
    characters = np.array(list(itertools.product(range(5), repeat=rank))[1:])
    real = token[:, :d - k].T
    real = real - real.mean(axis=-1, keepdims=True)
    power = (real ** 2).mean(axis=-1, keepdims=True)
    polar = np.exp(2j * np.pi * np.arange(1, 17)[None, :, None] * token[:, d - k:].T[:, None, :])

    result, arrays = [], {}
    significant = []
    for name, columns in (("real", real), ("periodic", polar)):
        if columns.size == 0:
            continue

        def statistic(orders):
            value = np.abs(spectra(columns, orders, rank))
            if name == "real":
                return np.divide(value ** 2, power[None], out=np.zeros_like(value),
                                 where=power[None] > 0)
            return value

        observed = statistic(order[None])[0]
        null = np.concatenate([statistic(batch).reshape(len(batch), -1).max(axis=1)
                               for batch in np.array_split(permutations, 16)])
        arrays[f"{name}_statistic"] = observed
        arrays[f"{name}_null_max"] = null
        picked = []
        for coordinate, curve in enumerate(observed):
            location = np.unravel_index(np.argmax(curve), curve.shape)
            frequency = characters[location[-1]].tolist()
            score = float(curve[location])
            corrected_p = (1 + int(np.count_nonzero(null >= score))) / 257
            result.append(dict(geometry=name, coordinate=coordinate if name == "real" else d - k + coordinate,
                               harmonic=location[0] + 1 if name == "periodic" else 1,
                               frequency=" ".join(map(str, frequency)), statistic=score,
                               max_null_p=corrected_p))
            if score > 0:
                picked.append(frequency)
            if corrected_p <= 0.05:
                significant.append(frequency)
        arrays[f"{name}_predicted_rank"] = rank_mod_5(picked, rank)
    arrays["characters"] = characters
    arrays["combined_significant_rank"] = rank_mod_5(significant, rank)
    return result, arrays


def check_spectral_oracle():
    vocabulary = np.array(list(itertools.product(range(-2, 3), repeat=2)))
    phases = vocabulary / 5
    rows, arrays = spectral_probe(phases, vocabulary, k=2)
    characters = arrays["characters"]
    for coordinate, character in enumerate(((1, 0), (0, 1))):
        frequency = np.flatnonzero((characters == character).all(axis=1))[0]
        np.testing.assert_allclose(arrays["periodic_statistic"][coordinate, 0, frequency], 1)
    assert all(np.isclose(row["statistic"], 1) for row in rows)
    assert arrays["periodic_predicted_rank"] == 2


def diagnostic_rows(output, manifest, specs):
    check_spectral_oracle()
    rows, ranks, query_rows = [], [], []
    for spec in specs:
        directory = output / "runs" / spec["id"]
        index = read_json(directory / "checkpoint-index.json")
        vocabulary = np.array(manifest["data"]["ranks"][str(spec["rank"])]["vocabulary"])
        task = spec["task"]
        split_hash = manifest["data"]["tasks"][task]["validation"]["hash"]
        validation = load_data(output, task, "validation", split_hash)
        ids = torch.randperm(len(validation[0]), generator=torch.Generator().manual_seed(241217))[:256]
        model = new_model(spec)
        for step in sorted({0, index["best"], index["latest"]}):
            checkpoint = index["checkpoints"][str(step)]
            path = directory / checkpoint["path"]
            if sha256(path) != checkpoint["sha256"]:
                raise RuntimeError(f"Checkpoint checksum mismatch at {path}")
            packet = torch.load(path, weights_only=True)
            token = packet["model"]["token"][:-1].double().numpy()
            entries, spectra_arrays = spectral_probe(token, vocabulary, spec["k"])
            roles = [name for name, value in (("initial", 0), ("best", index["best"]),
                                               ("terminal", index["latest"])) if step == value]
            state = dict(id=spec["id"], task=spec["task"], k=spec["k"], seed=spec["seed"],
                         step=step, roles=" ".join(roles))
            rows.extend(dict(state, **entry) for entry in entries)
            model.load_state_dict(packet["model"])
            probe = query_probe(model, validation[0][ids], validation[1][ids])
            write_json(directory / f"query-probe-{step:06d}.json", probe)
            query_rows.append(dict(state, **{key: value for key, value in probe.items()
                                             if isinstance(value, float)}))
            ranks.append(dict(state, real_rank=spectra_arrays.get("real_predicted_rank"),
                              periodic_rank=spectra_arrays.get("periodic_predicted_rank"),
                              combined_significant_rank=spectra_arrays["combined_significant_rank"]))
            with atomic(directory / f"embedding-spectra-{step:06d}.npz", "wb") as stream:
                np.savez_compressed(stream, **spectra_arrays)
    return rows, ranks, query_rows
