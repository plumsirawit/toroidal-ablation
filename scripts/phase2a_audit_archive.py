from collections import Counter
from datetime import datetime
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform

import numpy as np

from toroidal.phase2.a.data import digest


root = Path("outputs/phase2/a")
results = Path("results/phase2/a")
manifest_file = root / "manifest.json"
manifest = json.loads(manifest_file.read_bytes())
manifest_hash = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
assert manifest_file.read_bytes() == (results / "manifest.json").read_bytes()
inventory = json.loads((results / "checkpoint-index.json").read_bytes())
planned = {run["id"] for run in manifest["runs"] if run["tranche"]}
assert set(inventory) == planned
assert {path.name for path in (root / "runs").iterdir() if path.is_dir()} == planned

expected = {}
target = manifest["config"]["updates"]
milestones = set(manifest["config"]["checkpoints"])
for run, index in inventory.items():
    directory = root / "runs" / run
    assert index == json.loads((directory / "checkpoint-index.json").read_bytes()), run
    assert index["manifest_hash"] == manifest_hash, run
    assert index["latest"] == target and milestones <= set(map(int, index["checkpoints"])), run
    assert str(index["best"]) in index["checkpoints"], run
    complete = json.loads((directory / "complete.json").read_bytes())
    assert complete["manifest_hash"] == manifest_hash and complete["terminal"]["step"] == target, run
    assert complete["selected"]["step"] == index["best"], run
    for entry in index["checkpoints"].values():
        path = directory / entry["path"]
        expected[path] = entry

assert {path for path in (root / "runs").rglob("*.pt")} == set(expected)
datasets = 0
for task, splits in manifest["data"]["tasks"].items():
    for split, entry in splits.items():
        with np.load(root / "data" / task / f"{split}.npz", allow_pickle=False) as data:
            assert digest(data["inputs"], data["target"]) == entry["hash"], (task, split)
        datasets += 1

paths = [manifest_file, root / "pilot.json"]
for name in ("runs", "data", "logs", "attempt-24392256", "supervision"):
    paths.extend(path for path in (root / name).rglob("*")
                 if path.is_file() and path.suffix not in {".pyc", ".lock", ".tmp"}
                 and not path.name.startswith("archive-audit-"))
assert set(expected) <= set(paths)

files_by_directory, bytes_by_directory = Counter(), Counter()
with (results / "euler-backup.sha256.tmp").open("w") as output:
    for path in sorted(paths):
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        size = path.stat().st_size
        if path in expected:
            assert checksum.hexdigest() == expected[path]["sha256"], path
            assert size == expected[path]["bytes"], path
        relative = path.relative_to(root)
        output.write(f"{checksum.hexdigest()}  {relative.as_posix()}\n")
        files_by_directory[relative.parts[0]] += 1
        bytes_by_directory[relative.parts[0]] += size
(results / "euler-backup.sha256.tmp").replace(results / "euler-backup.sha256")

audit = {
    "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "run_manifest_sha256": manifest_hash,
    "validation_runs": len(planned),
    "optimizer_steps_per_run": target,
    "checkpoints_verified_against_run_indexes": len(expected),
    "dataset_splits_verified_against_manifest": datasets,
    "backup_files": len(paths),
    "backup_bytes": sum(bytes_by_directory.values()),
    "file_counts": dict(sorted(files_by_directory.items())),
    "file_bytes": dict(sorted(bytes_by_directory.items())),
}
(results / "archive-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
packages = sorted((dist.metadata["Name"], dist.version) for dist in metadata.distributions())
(results / "cpu-environment.txt").write_text(
    f"Python {platform.python_version()}\n" + "".join(f"{name}=={version}\n" for name, version in packages))
print(json.dumps(audit, indent=2))
