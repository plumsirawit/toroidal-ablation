"""Validation-only resource pilot and train-only memorization."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import platform
import resource
from time import perf_counter

import torch

from .study import configure_cpu, load_data
from .train import CyclingSampler, evaluate, new_model, optimizer_for, stability, update

PILOT_UPDATES = 240


def timing(output, summary, config, spec):
    task = spec["task"]
    hashes = summary["tasks"][task]
    train, val = [load_data(output, task, name, hashes[name]["hash"])
                  for name in ("train", "validation")]
    model = new_model(spec)
    optimizer = optimizer_for(model, config)
    sampler = CyclingSampler(len(train[0]), spec["seed"])
    batch_size = config["batch_size"]
    elapsed = []
    for step in range(PILOT_UPDATES + 20):
        tick = perf_counter()
        ids = sampler.batch(batch_size)
        update(model, optimizer, train[0][ids], train[1][ids])
        if step >= 20:
            elapsed.append(perf_counter() - tick)

    tick = perf_counter()
    validation = evaluate(model, val, batch_size)
    validation_seconds = perf_counter() - tick
    tick = perf_counter()
    evaluate(model, train, batch_size, slice(0, config["train_probe_size"]))
    probe_seconds = perf_counter() - tick
    tick = perf_counter()
    train_metrics = evaluate(model, train, batch_size)
    full_train_seconds = perf_counter() - tick
    diagnostics = stability(model, train[0])
    evaluation_count = config["updates"] // config["evaluation_interval"] + 1
    milestone_count = len(config["checkpoints"])
    update_seconds = sum(elapsed) / len(elapsed)
    projection = (update_seconds * config["updates"] + validation_seconds * evaluation_count
                  + full_train_seconds * milestone_count
                  + probe_seconds * (evaluation_count - milestone_count))
    return dict(spec=spec, timed_updates=len(elapsed), update_seconds=update_seconds,
                validation_seconds=validation_seconds, train_probe_seconds=probe_seconds,
                full_train_seconds=full_train_seconds, projected_run_seconds=projection,
                train=train_metrics, validation=validation, stability=diagnostics,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def memorize(output, summary, config, spec):
    task = spec["task"]
    train = load_data(output, task, "train", summary["tasks"][task]["train"]["hash"])
    ids = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(240614))[:16]
    small = tuple(part[ids] for part in train)
    model = new_model(spec)
    optimizer = optimizer_for(model, config)
    initial = evaluate(model, small, 128)
    for _ in range(500):
        update(model, optimizer, *small)
    return dict(spec=spec, updates=500, initial=initial, terminal=evaluate(model, small, 128))


def run_pilot(output, summary, config, runs):
    seed = config["seeds"][0]
    tranche = [spec for spec in runs if spec["tranche"] and spec["seed"] == seed]
    endpoints = [spec for spec in runs if spec["k"] == spec["d"] and spec["seed"] == seed
                 and (spec["task"], spec["d"]) in {("A-mod-2", 16), ("A-add-3", 32)}]
    with ProcessPoolExecutor(max_workers=config["cpu_workers"], mp_context=multiprocessing.get_context("spawn"),
                             initializer=configure_cpu) as pool:
        futures = [pool.submit(timing, output, summary, config, spec) for spec in tranche]
        timings = [future.result() for future in futures]
        extra = [pool.submit(timing, output, summary, config, spec) for spec in endpoints]
        probes = [next(spec for spec in tranche if spec["task"] == "A-mod-2" and spec["k"] == 0),
                  next(spec for spec in endpoints if spec["task"] == "A-mod-2")]
        overfit = [pool.submit(memorize, output, summary, config, spec) for spec in probes]
        smoke = [future.result() for future in extra]
        memorization = [future.result() for future in overfit]

    # The main schedule submits one eight-arm wave per seed. Use the slowest
    # arm in each wave, with a margin for I/O, CPU model and queue variation.
    padded_seconds = max(row["projected_run_seconds"] for row in timings) * len(config["seeds"]) * 1.5
    return dict(host=platform.node(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                timings=timings, endpoint_smoke=smoke, memorization=memorization,
                projected_tranche_hours_with_margin=padded_seconds / 3600,
                upper_worker_rss_gib=sum(row["max_rss_kib"] for row in timings) / (1024 ** 2))
