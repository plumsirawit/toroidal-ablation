"""Branch D command line: python -m toroidal.phase2.d <command> ..."""

import argparse
import json
from pathlib import Path

from . import d0, d1, d1_eval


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
    for name in ("d1-evaluator", "d1-pilot", "d1-freeze", "d1-run"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--config", type=Path, default=d1.CONFIG)
        p.add_argument("--device", default="cuda")
        if name in ("d1-evaluator", "d1-pilot", "d1-run"):
            p.add_argument("--dataset", required=True, choices=["mnist", "fashion-mnist"])
        if name in ("d1-pilot", "d1-run"):
            p.add_argument("--geometry", required=True, choices=["E12", "M04", "M08", "T12", "Q12"])
        if name == "d1-run":
            p.add_argument("--seed", type=int, required=True)
        if name == "d1-freeze":
            p.add_argument("--pilot-summary", type=Path, required=True)
    for name in ("d1-audit", "d1-evaluate", "d1-control", "d1-tables"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--device", default="cpu")
        if name == "d1-evaluate":
            p.add_argument("--dataset", choices=["mnist", "fashion-mnist"], default=None)
            p.add_argument("--run-id", default=None)
        if name == "d1-control":
            p.add_argument("--kind", choices=["chart", "sensitivity"], required=True)
            p.add_argument("--run-id", required=True)
        if name == "d1-tables":
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    log = lambda message: print(message, flush=True)
    if args.command in ("d1-audit", "d1-evaluate", "d1-control", "d1-tables"):
        if args.command == "d1-audit":
            result = d1_eval.audit(args.root)
            print(json.dumps({k: result[k] for k in ("runs", "complete", "passed")}), len(result["problems"]), "problems")
        elif args.command == "d1-evaluate":
            d1_eval.evaluate_all(args.root, args.device, datasets=None if args.dataset is None else [args.dataset],
                                 run_ids=None if args.run_id is None else {args.run_id}, log=log)
        elif args.command == "d1-control":
            frozen = d1_eval.read_json(args.root / "manifest.json")
            run = [r for r in frozen["plan"] if r["id"] == args.run_id][0]
            function = d1_eval.chart_control if args.kind == "chart" else d1_eval.sampling_sensitivity
            if args.kind == "chart":
                function(args.root, frozen["config"], run, args.device, log=log)
            else:
                function(args.root, frozen["config"], run, args.device)
        else:
            d1_eval.write_tables(args.root, args.output)
        return
    if args.command.startswith("d1-"):
        config = json.loads(args.config.read_text())
        if args.command == "d1-evaluator":
            d1.train_evaluator(args.root, config, args.dataset, args.device, log=log)
        elif args.command == "d1-pilot":
            d1.pilot(args.root, config, args.dataset, args.geometry, args.device, log=log)
        elif args.command == "d1-freeze":
            frozen = d1.freeze(args.root, config, args.device, json.loads(args.pilot_summary.read_text()))
            print(f"Frozen D1 plan of {len(frozen['plan'])} pipelines as {frozen['freeze_id']}")
        else:
            d1.run_frozen(args.root, args.dataset, args.geometry, args.seed, args.device, log=log)
        return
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
