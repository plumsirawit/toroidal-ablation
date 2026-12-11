"""Branch D command line: python -m toroidal.phase2.d <command> ..."""

import argparse
import json
from pathlib import Path

from . import d0


def main():
    parser = argparse.ArgumentParser(prog="python -m toroidal.phase2.d")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("d0-manifest", "d0-oracle", "d0-train", "d0-report", "d0-discrimination"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--config", type=Path, default=d0.CONFIG)
        p.add_argument("--device", default="cuda")
        if name in ("d0-oracle", "d0-train", "d0-discrimination"):
            p.add_argument("--geometry", required=True, choices=["R3", "T3", "Q3"])
        if name == "d0-train":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--steps", type=int, default=None, help="Defaults to the configured horizon")
        if name == "d0-report":
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.command == "d0-manifest":
        d0.manifest(args.root, config, args.device)
    elif args.command == "d0-oracle":
        d0.run_geometry_oracle(args.root, config, args.geometry, args.device)
    elif args.command == "d0-discrimination":
        d0.discrimination(args.root, config, args.geometry, args.device)
    elif args.command == "d0-train":
        d0.run_learned(args.root, config, args.geometry, args.seed, args.device, steps=args.steps,
                       log=lambda message: print(message, flush=True))
    else:
        summary = d0.report(args.root, config, args.output)
        print(json.dumps({g: {k: v for k, v in d.items() if k in ("passed", "oracle_passed", "learned_passed")}
                          for g, d in summary["decisions"].items()}, indent=2))


if __name__ == "__main__":
    main()
