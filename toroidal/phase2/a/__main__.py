"""CLI for the approved Phase 2A validation tranche."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

from .export import export_progress
from .pilot import run_pilot
from .study import (CONFIG, DEFAULT_OUTPUT, ROOT, backend, configure_cpu, freeze, plan,
                    prepare, read_json, sha256, source_hashes, write_json)
from .train import exclusive, run_one


def check_worker_launch(output, data, config, runs):
    """Exercise the actual spawned training worker before freezing the cohort."""
    spec = next(run for run in runs if run["tranche"])
    probe_config = dict(config, updates=2, checkpoints=[0, 2])
    manifest = dict(config=probe_config, data=data, backend=backend(), source=source_hashes())
    with TemporaryDirectory(prefix="launch-check-", dir=output) as directory:
        probe = Path(directory)
        (probe / "data").symlink_to(output / "data", target_is_directory=True)
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=configure_cpu) as pool:
            pool.submit(run_one, probe, manifest, "launch-check", spec).result()
        index = read_json(probe / "runs" / spec["id"] / "checkpoint-index.json")
        if index["latest"] != 2 or len(index["checkpoints"]) != 2:
            raise RuntimeError("Worker launch did not write both smoke-test checkpoints")
    print("CLI worker launch check passed", flush=True)


def gate0(output, hours_available):
    config = read_json(CONFIG)
    path = output / "manifest.json"
    if path.exists():
        manifest = read_json(path)
        verify(manifest)
        return
    data = prepare(output)
    runs = plan(config)
    check_worker_launch(output, data, config, runs)
    pilot = run_pilot(output, data, config, runs)
    write_json(output / "pilot.json", pilot)
    print(f"Projected tranche duration with margin: {pilot['projected_tranche_hours_with_margin']:.2f} hours",
          flush=True)
    if pilot["projected_tranche_hours_with_margin"] > hours_available:
        raise RuntimeError("CPU timing exceeds the available tranche wall time")
    if pilot["upper_worker_rss_gib"] >= 28:
        raise RuntimeError("CPU pilot leaves insufficient memory headroom")
    if any(probe["terminal"]["joint"] < 0.95 for probe in pilot["memorization"]):
        raise RuntimeError("A train-only small subset memorization endpoint failed")
    freeze(output, data, pilot)


def verify(manifest):
    if manifest["config"] != read_json(CONFIG) or manifest["source"] != source_hashes():
        raise RuntimeError("Source or configuration differs from frozen manifest")
    if manifest["backend"] != backend():
        raise RuntimeError("CPU backend differs from frozen manifest")


def tranche(output):
    manifest_path = output / "manifest.json"
    manifest = read_json(manifest_path)
    verify(manifest)
    frozen_hash = sha256(manifest_path)
    config = manifest["config"]
    print(f"Manifest SHA-256 {frozen_hash}", flush=True)
    failures = []
    destination = ROOT / "results/phase2/a"
    for seed in config["seeds"]:
        wave = [spec for spec in manifest["runs"] if spec["tranche"] and spec["seed"] == seed]
        pending = [spec for spec in wave if not (output / "runs" / spec["id"] / "complete.json").exists()]
        if pending:
            with ProcessPoolExecutor(max_workers=config["cpu_workers"],
                                     mp_context=multiprocessing.get_context("spawn"),
                                     initializer=configure_cpu) as pool:
                jobs = {pool.submit(run_one, output, manifest, frozen_hash, spec): spec for spec in pending}
                for job, spec in jobs.items():
                    try:
                        job.result()
                    except Exception as error:
                        write_json(output / "runs" / spec["id"] / "error.json",
                                   {"error": traceback.format_exc()})
                        print(f"Failed {spec['id']}: {error}", file=sys.stderr, flush=True)
                        failures.append(spec["id"])
        export_progress(output, manifest, destination)
        if failures:
            raise RuntimeError(f"Validation tranche paused at seed {seed}: {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("gate0", "tranche", "export"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hours-available", type=float, default=22)
    args = parser.parse_args()
    output = args.output.resolve()
    configure_cpu()
    with exclusive(output / "controller.lock"):
        if args.command == "export":
            export_progress(output, read_json(output / "manifest.json"), ROOT / "results/phase2/a")
            return
        if "SLURM_JOB_ID" not in os.environ:
            parser.error("Gate 0 and tranche must run in an Euler Slurm allocation")
        if args.command == "gate0":
            gate0(output, args.hours_available)
        else:
            tranche(output)


if __name__ == "__main__":
    main()
