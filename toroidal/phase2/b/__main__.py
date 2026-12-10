"""Run the frozen Phase II Branch B protocol and validation-gated diagnostic."""

import argparse
from collections import Counter
from itertools import groupby
import fcntl
import json
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np
import torch

from toroidal.attempt2.train import runtime
from .data import make_dataset, load_partition, hashes
from .metrics import evaluate
from .protocol import (CONFIG, batch_digest, batch_order, code_commit, environment, manifest, now,
                       plan, read_json, source_hashes, spec, stable_hash, write_json, build_model)
from .runner import checkpoint_path, current_status, packet, run_grid


def load_study(root, device):
    frozen=read_json(root/"manifest.json")
    rows=read_json(root/"plan.json")
    contents={key:value for key,value in frozen.items() if key!="freeze_id"}
    if (stable_hash(contents)!=frozen["freeze_id"] or frozen["sources"]!=source_hashes()
            or frozen["plan_hash"]!=stable_hash(rows)):
        raise ValueError("Frozen protocol or code differs from the original")
    if frozen["device"] != str(device) or frozen["hardware"]["torch"] != str(torch.__version__):
        raise ValueError("Use the frozen device and PyTorch build")
    for filename,key,field in (("vocabulary","vocabulary","vocabulary_hash"),("coverage","groups","coverage_hash")):
        observed=hashes({key:np.load(root/"data"/f"{filename}.npy")})[key]
        if observed != frozen["data"][field]:
            raise ValueError(f"Frozen {filename} differs")
    for name in ("train","validation"):
        with np.load(root/"data"/f"{name}.npz") as archive:
            if hashes({key:archive[key] for key in archive.files}) != frozen["data"]["partitions"][name]["hashes"]:
                raise ValueError(f"Frozen {name} partition differs")
    return frozen,rows


def result_records(folder, specs):
    completed,failures=[],[]
    for specification in specs:
        run=folder/specification["run_id"]
        state=current_status(run)
        if state=="trained":
            completed.append(read_json(run/"trained.json"))
        elif state=="failed":
            failures.append(read_json(sorted(run.glob("attempt-*/status.json"))[-1]))
        else:
            raise ValueError(f"Unresolved {specification['run_id']} ({state})")
    return completed,failures


def capacity_plan(root, frozen, rows):
    path=root/"diagnostic-plan.json"
    if path.is_file():
        record=read_json(path)
        if record["freeze_id"] != frozen["freeze_id"]:
            raise ValueError("Diagnostic plan belongs to a different study")
        return record
    config=frozen["config"]
    settings=config["diagnostic"]
    main,failures=result_records(root/"runs",rows)
    by_task={}
    wide,continued=[],[]
    for task in config["tasks"]:
        means={}
        for group in config["groups"]:
            subset=[r for r in main if r["task"]==task and r["group"]==group]
            means[group]={split:mean(r["terminal"][split]["accuracy"] for r in subset) if subset else None
                          for split in ("train","validation")}
            means[group]["completed"]=len(subset)
        trigger=any(value["train"] is None or value["train"] < settings["train_accuracy_threshold"] for value in means.values())
        trigger|=any(means[g]["validation"] is None or means[g]["validation"] < settings["euclidean_validation_accuracy_threshold"]
                     for g in ("R3","R5"))
        by_task[task]={"triggered":trigger,"means":means}
        if trigger:
            for group in ("R3","H3"):
                for seed in config["seeds"][:settings["seeds"]]:
                    wide.append(spec(config,task,group,seed,settings["width"],settings["steps"]))
                    continued.append(spec(config,task,group,seed,config["width"],settings["steps"]))
    available={r["run_id"] for r in main}
    skipped=[item["run_id"] for item in continued if item["run_id"] not in available]
    record={"freeze_id":frozen["freeze_id"],"frozen_utc":now(),"gate":by_task,"wide":wide,
            "continued":[item for item in continued if item["run_id"] in available],
            "skipped_continuations":skipped,"main_failures":failures,
            "evaluation":"validation only at 30,000 and 100,000 updates"}
    write_json(path,record)
    return record


def score_main(root,frozen,rows,device):
    result=root/"evaluation.json"
    if result.is_file():
        return
    completed,failures=result_records(root/"runs",rows)
    capacity=read_json(root/"diagnostic-plan.json")
    for name in ("wide","continued"):
        result_records(root/"diagnostic"/name,capacity[name])
    with np.load(root/"data/test.npz") as archive:
        if hashes({key:archive[key] for key in archive.files}) != frozen["data"]["partitions"]["test"]["hashes"]:
            raise ValueError("Frozen test partition differs")
    test={task:load_partition(root,"test",task,device) for task in frozen["config"]["tasks"]}
    for row in completed:
        model=build_model(row,device)
        path=root/"runs"/row["run_id"]/row["attempt"]
        scores={}
        for name in ("terminal","best"):
            saved=packet(checkpoint_path(path,row[name]["step"]))
            model.load_state_dict(saved["model"])
            scores[name]=evaluate(model,test[row["task"]],detailed=True)
        row["test"]=scores
    write_json(result,{"freeze_id":frozen["freeze_id"],"evaluated_utc":now(),"runs":completed,"failures":failures})
    print(f"Held-out evaluation complete for {len(completed)} runs; {len(failures)} failures",flush=True)


@torch.inference_mode()
def inference_pilot(row, root, device):
    model=build_model(row,device)
    weights=checkpoint_path(root/"runs"/row["run_id"]/row["attempt"],row["steps"])
    model.load_state_dict(packet(weights)["model"])
    pairs=load_partition(root,"validation",row["task"],device)[0][:256]
    for _ in range(20):
        model(pairs)
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    start=time.perf_counter()
    for _ in range(100):
        model(pairs)
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter()-start)/100


def pilot(root, config, mode, group_size, steps, device):
    source=make_dataset(root,config,include_test=False)
    c={**config,"steps":steps,"milestones":[0,steps],"diagnostic":{**config["diagnostic"],"additional_milestones":[]}}
    train_size=source["partitions"]["train"]["size"]
    seeds=c["seeds"][:group_size]
    fingerprints={str(seed):{str(steps):batch_digest(batch_order(c,train_size,seed,steps))}
                  for seed in seeds}
    pilot_manifest={"config":c,"data":source,"freeze_id":"validation-only-pilot",
                    "batch_hashes":fingerprints,"source_revision":code_commit()}
    rows=[]
    for task in c["tasks"]:
        for name in c["groups"]:
            selected=seeds if name in ("R3","H5") else seeds[:1]
            rows.extend(spec(c,task,name,seed) for seed in selected)
    rows.extend(spec(c,"B-nc","H3",seed,c["diagnostic"]["width"]) for seed in seeds)
    start=time.perf_counter()
    run_grid(root,root/"runs",rows,pilot_manifest,device,mode,group_size)
    runs,failed=result_records(root/"runs",rows)
    if failed:
        raise RuntimeError(f"Pilot recorded {len(failed)} failed runs")
    profiles=[]
    measured=set()
    for row in runs:
        last=row["terminal"]
        profiles.append({**{k:row[k] for k in ("run_id","task","group","width","steps","parameter_count","end_to_end_seconds")},
                         **{k:last[k] for k in ("training_seconds","evaluation_seconds","gpu_allocated_peak_bytes",
                                                "gpu_reserved_peak_bytes") if k in last}})
        cell=row["task"],row["group"],row["width"]
        if cell not in measured:
            profiles[-1]["inference_seconds_per_256_validation_pairs"]=inference_pilot(row,root,device)
            measured.add(cell)
    write_json(root/"pilot.json",{"device":str(device),"mode":mode,"group_size":group_size,"elapsed":time.perf_counter()-start,
                                  "environment":environment(device),"argv":sys.argv,"runs":profiles})
    print(f"Validation-only pilot completed {len(runs)} independent trajectories",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pilot","freeze","train","diagnostic","evaluate","status"))
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--mode",choices=("eager","graph"),default="eager")
    parser.add_argument("--group-size",type=int,default=1)
    parser.add_argument("--pilot-steps",type=int,default=1200)
    parser.add_argument("--pilot-report",type=Path)
    args=parser.parse_args()
    root=args.root
    if args.action=="status":
        for key,rows in groupby(read_json(root/"plan.json"),key=lambda s:(s["task"],s["group"])):
            print(*key,dict(Counter(current_status(root/"runs"/r["run_id"]) for r in rows)))
        if (root/"diagnostic-plan.json").is_file():
            record=read_json(root/"diagnostic-plan.json")
            for name in ("wide","continued"):
                print(name,dict(Counter(current_status(root/"diagnostic"/name/s["run_id"]) for s in record[name])))
        return
    device=torch.device(args.device)
    runtime(device)
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=="pilot":
            pilot(root,read_json(args.config),args.mode,args.group_size,args.pilot_steps,device)
            return
        if args.action=="freeze":
            if (root/"manifest.json").exists() or args.pilot_report is None:
                raise ValueError("Use a new root and supply completed pilot evidence")
            c=read_json(args.config)
            smoke=read_json(args.pilot_report)
            if smoke["device"]!=str(device) or smoke["mode"]!=args.mode or smoke["group_size"]!=args.group_size:
                raise ValueError("Freeze must use the tested execution settings")
            rows=plan(c)
            if len(rows)!=120 or len({r["run_id"] for r in rows})!=120:
                raise ValueError("Expected all 120 unique trajectories")
            for row in rows:
                build_model(row)
            data=make_dataset(root,c,include_test=True)
            frozen=manifest(c,data,rows,smoke,device,[sys.executable,"-m","toroidal.phase2.b",*sys.argv[1:]])
            write_json(root/"plan.json",rows)
            write_json(root/"manifest.json",frozen)
            print(f"Frozen {len(rows)} planned trajectories as {frozen['freeze_id']}",flush=True)
            return
        frozen,rows=load_study(root,device)
        smoke=frozen["pilot"]
        mode,group_size=(smoke[key] for key in ("mode","group_size"))
        with (root/"commands.jsonl").open("a") as stream:
            stream.write(json.dumps({"at":now(),"argv":[sys.executable,"-m","toroidal.phase2.b",*sys.argv[1:]]})+"\n")
        if args.action=="train":
            run_grid(root,root/"runs",rows,frozen,device,mode,group_size)
        elif args.action=="diagnostic":
            record=capacity_plan(root,frozen,rows)
            for name in ("wide","continued"):
                run_grid(root,root/"diagnostic"/name,record[name],frozen,device,mode,group_size,
                         continuation=root/"runs" if name=="continued" else None)
        else:
            score_main(root,frozen,rows,device)


if __name__=="__main__":
    main()
