"""Freeze, train, audit and evaluate Phase II Branch B Attempt 2."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from toroidal.attempt2.analyze import write_csv
from toroidal.attempt2.train import runtime
from toroidal.phase2.b.metrics import evaluate
from toroidal.phase2.b.runner import checkpoint_path, packet
from .audit import audit
from .data import FITTING, hashes, fit_partition, held_out, panel_table, pilot_panels, save_panel
from .protocol import (CONFIG, batch_hash, build_model, code_commit, environment, now, plan, read_json,
                       source_hashes, spec, stable_hash, state_hash, stream, write_json)
from .runner import status, train


def prepare(root, c, seeds, cache):
    resolved = []
    for panel in seeds:
        data = save_panel(root,panel,c["probe_count"])
        data["batch_hash"] = batch_hash(stream(data,c,cache))
        data["initialization_hashes"] = {}
        for task in c["tasks"]:
            initial = {state_hash(build_model(spec(c,panel,task,arm))) for arm in c["arms"]}
            if len(initial)!=1:
                raise ValueError("The factorial arms do not share identical initialization")
            data["initialization_hashes"][task] = initial.pop()
        resolved.append(data)
    return resolved


def freeze(root, args, device):
    if (root/"manifest.json").exists() or args.pilot_report is None:
        raise ValueError("Supply completed pilot evidence and a fresh archive directory")
    config = read_json(args.config)
    smoke = read_json(args.pilot_report)
    execution = {"mode":args.mode,"group_size":args.group_size,"graph_steps":args.graph_steps,"device":str(device)}
    if smoke["execution"]!=execution:
        raise ValueError("Frozen execution settings must match the chosen validation pilot")
    c_hash = stable_hash(config)
    if c_hash!=smoke["study_config_hash"]:
        raise ValueError("Pilot used a different study configuration")
    if config["steps"]!=30000 or config["panels"]!=48 or execution["group_size"]<1:
        raise ValueError("Main freeze requires the prespecified horizon and panel count")
    seeds = panel_table(config["panel_entropy"],config["panels"])
    panels = prepare(root,config,seeds,args.cache)
    grid = plan(config,panels)
    if len(grid)!=576 or len({r["run_id"] for r in grid})!=576:
        raise ValueError("Unexpected size of frozen grid")
    checkpoint_choices = {"detailed":["first eight panels","best, lower median, worst by minimum validation loss"],
                          "ties":"ascending panel number","alignment_fit_tokens":90,"alignment_holdout_tokens":35,
                          "intervention_splits":["train","validation"],
                          "sustained":"time at confirmation, the third consecutive logged attainment"}
    analytical_sources = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("analyze.py","interpret.py")}
    contents = {"config":config,"panels":panels,"plan_hash":stable_hash(grid),"execution":execution,
                "source_revision":code_commit(),"sources":source_hashes(),"pilot":smoke,
                "analytical_sources":analytical_sources,
                "hardware":environment(device),"freeze_utc":now(),"checkpoint_choices":checkpoint_choices,
                "command":[sys.executable,"-m","toroidal.phase2.b.attempt2",*sys.argv[1:]]}
    frozen = {**contents,"freeze_id":stable_hash(contents)}
    export_panels(root,panels,config)
    write_json(root/"plan.json",grid)
    write_json(root/"manifest.json",frozen)
    print(f"Frozen {len(grid)} panel/arm/task runs as {frozen['freeze_id']}",flush=True)


def export_panels(root, panels, config):
    rows,classes = [],[]
    for panel in panels:
        row = {key:panel[key] for key in ("panel","vocabulary","partition","training","vocabulary_hash",
                                         "coverage_groups","coverage_hash","batch_hash")}
        for name,part in panel["splits"].items():
            row[f"{name}_size"] = part["size"]
            row[f"{name}_pairs_sha256"] = part["hashes"]["pairs"]
            for task in config["tasks"]:
                for j,counts in enumerate(part["class_counts"][task]):
                    classes.extend({"panel":panel["panel"],"split":name,"task":task,"component":j,
                                    "categorical_id":i,"target_coordinate":i-len(counts)//2,"count":count}
                                   for i,count in enumerate(counts))
        rows.append(row)
    write_csv(root/"panels.csv",rows)
    write_csv(root/"class_counts.csv",classes)


def load(root, device):
    frozen,rows = (read_json(root/file) for file in ("manifest.json","plan.json"))
    contents = {key:value for key,value in frozen.items() if key!="freeze_id"}
    if stable_hash(contents)!=frozen["freeze_id"] or stable_hash(rows)!=frozen["plan_hash"] or source_hashes()!=frozen["sources"]:
        raise ValueError("Frozen plan, manifest or sources have changed")
    if frozen["execution"]["device"]!=str(device) or frozen["hardware"]["torch"]!=str(torch.__version__):
        raise ValueError("Use the frozen device and PyTorch software build")
    for panel in frozen["panels"]:
        folder = root/"data"/f"panel-{panel['panel']:03d}"
        if hashes({"vocabulary":np.load(folder/"vocabulary.npy")})["vocabulary"]!=panel["vocabulary_hash"]:
            raise ValueError("Frozen vocabulary bytes differ")
        for name in FITTING:
            with np.load(folder/f"{name}.npz") as archive:
                observed = hashes({key:archive[key] for key in archive.files})
            if observed!=panel["splits"][name]["hashes"]:
                raise ValueError(f"Frozen {name} partition differs")
    return frozen,rows


@torch.inference_mode()
def inference_pilot(root, row, device):
    model = build_model(row,device)
    path = root/"runs"/row["run_id"]/row["attempt"]
    model.load_state_dict(packet(checkpoint_path(path,row["steps"]))["model"])
    x = fit_partition(root,row["panel"],"validation",row["task"],device)[0][:256]
    for _ in range(20):
        model(x)
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(100):
        model(x)
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter()-start)/100


def pilot(root, args, device):
    config = read_json(args.config)
    main = panel_table(config["panel_entropy"],config["panels"])
    entropy,seeds = pilot_panels(config,args.pilot_panels,main)
    c = {**config,"steps":config["pilot_steps"],"milestones":[0,config["pilot_steps"]]}
    panels = prepare(root,c,seeds,args.cache)
    rows = plan(c,panels)
    execution = {"mode":args.mode,"group_size":args.group_size,"graph_steps":args.graph_steps,"device":str(device)}
    manifest = {"config":c,"panels":panels,"execution":execution,"source_revision":code_commit(),
                "freeze_id":stable_hash({"pilot_entropy":entropy,"config":c,"execution":execution})}
    start = time.perf_counter()
    train(root,rows,manifest,device,args.cache)
    status_counts = Counter(status(root/"runs"/r["run_id"]) for r in rows)
    if status_counts != {"trained":len(rows)}:
        raise ValueError(f"Pilot status {dict(status_counts)}")
    profiles = []
    for row in rows:
        item = read_json(root/"runs"/row["run_id"]/"trained.json")
        last = item["terminal"]
        profile = {**{key:row[key] for key in ("run_id","panel","task","arm","steps","F","O","parameter_count")},
                   **{key:last.get(key) for key in ("training_seconds","evaluation_seconds","wall_seconds",
                                                   "gpu_allocated_peak_bytes","gpu_reserved_peak_bytes")}}
        if row["panel"]==1:
            profile["inference_seconds_per_256"] = inference_pilot(root,item,device)
        profiles.append(profile)
    report = {"execution":execution,"study_config_hash":stable_hash(config),"pilot_entropy":entropy,
              "panel_seeds":seeds,"elapsed_seconds":time.perf_counter()-start,
              "hardware":environment(device),"profiles":profiles,"assessment":"train/validation only",
              "command":[sys.executable,"-m","toroidal.phase2.b.attempt2",*sys.argv[1:]]}
    assert not list((root/"data").glob("*/test.npz"))
    write_json(root/"pilot.json",report)
    print(f"Validation-only pilot completed {len(rows)} runs",flush=True)


@torch.inference_mode()
def endpoint_metrics(model, task, data):
    values = evaluate(model,data,detailed=True)
    pairs,labels = data
    logits = model(pairs)
    prediction = torch.stack([r.argmax(dim=-1) for r in logits],dim=1)
    lookup = torch.empty(125**2,dtype=torch.long,device=pairs.device)
    lookup[pairs[:,0]*125+pairs[:,1]] = torch.arange(len(pairs),device=pairs.device)
    reverse = lookup[pairs[:,1]*125+pairs[:,0]]
    changed = labels[:,2]!=labels[reverse,2]
    center = prediction[:,2]==labels[:,2]
    values["reversal_sensitive_central_accuracy"] = center[changed].float().mean().item() if task=="B-nc" else None
    values["prediction_reversal_joint_consistency"] = (prediction==prediction[reverse]).all(dim=1).float().mean().item()
    values["prediction_reversal_central_consistency"] = (prediction[:,2]==prediction[reverse,2]).float().mean().item()
    values["component_logit_rms"] = [z.square().mean().sqrt().item() for z in logits]
    return values


def score(root, manifest, grid, device):
    out = root/"evaluation.json"
    if out.is_file():
        return
    completed,failures = audit(root,grid,manifest)
    panels = {p["panel"]:p for p in manifest["panels"]}
    observed = {}
    for row in completed:
        key = row["panel"],row["task"]
        if key not in observed:
            observed = {key:held_out(panels[row["panel"]],row["task"],device)}
        test = observed[key]
        model = build_model(row,device)
        attempt = root/"runs"/row["run_id"]/row["attempt"]
        scores = {}
        for endpoint in ("terminal","best"):
            step = row[endpoint]["step"]
            if endpoint=="best" and step==row["terminal"]["step"]:
                scores[endpoint] = scores["terminal"]
            else:
                model.load_state_dict(packet(checkpoint_path(attempt,step))["model"])
                scores[endpoint] = endpoint_metrics(model,row["task"],test)
        row["test"] = scores
    write_json(out,{"freeze_id":manifest["freeze_id"],"evaluated_utc":now(),"runs":completed,"failures":failures})
    print(f"Evaluated {len(completed)} terminal and validation-selected main runs",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pilot","freeze","train","audit","evaluate","status"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--cache",type=Path,default=Path("/tmp/toroidal-phase2b-attempt2/batches"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--mode",choices=("eager","graph"),default="eager")
    parser.add_argument("--group-size",type=int,default=1)
    parser.add_argument("--graph-steps",type=int,default=10)
    parser.add_argument("--pilot-panels",type=int,default=8)
    parser.add_argument("--pilot-report",type=Path)
    args = parser.parse_args()
    root = args.root
    if args.action=="status":
        groups = defaultdict(Counter)
        for r in read_json(root/"plan.json"):
            groups[r["task"],r["arm"]][status(root/"runs"/r["run_id"])] += 1
        for cell,counts in groups.items():
            print(*cell,dict(counts))
        return
    device = torch.device(args.device)
    runtime(device)
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=="pilot":
            pilot(root,args,device)
        elif args.action=="freeze":
            freeze(root,args,device)
        else:
            manifest,rows = load(root,device)
            with (root/"commands.jsonl").open("a") as log:
                log.write(json.dumps({"at":now(),"argv":[sys.executable,"-m","toroidal.phase2.b.attempt2",*sys.argv[1:]]})+"\n")
            if args.action=="train":
                train(root,rows,manifest,device,args.cache)
            elif args.action=="audit":
                done,failed = audit(root,rows,manifest)
                print(f"Audit passed for {len(done)} completed and {len(failed)} failed runs",flush=True)
            else:
                score(root,manifest,rows,device)


if __name__=="__main__":
    main()
