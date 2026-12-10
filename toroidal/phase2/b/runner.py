"""Independent training trajectories, durable packets and fixed-step continuations."""

from collections import defaultdict
import gzip
import json
import math
import time

import numpy as np
import torch

from toroidal.attempt2.checkpoint import copy_tensors, save_atomic
from toroidal.attempt2.train import new_attempt, optimizer_updates
from .data import fit_data
from .metrics import diagnostic, evaluate
from .optimization import Engine, IntrinsicAdam
from .protocol import (FORMAT, batch_digest, batch_order, build_model, checkpoints, now, read_json, schedule, write_json)


def packet(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def checkpoint_path(attempt,step):
    return attempt/"checkpoints"/f"{step:06d}.pt"


def curve_rows(path):
    with gzip.open(path,"rt") as stream:
        return [json.loads(line) for line in stream]


def resume_point(run_path):
    for file in sorted(run_path.glob("attempt-*/resume.json"), reverse=True):
        record = read_json(file)
        if all(checkpoint_path(file.parent,record[key]).is_file() for key in ("step","best")):
            return file.parent, record
    return None


class Recorder:
    def __init__(self, root, spec, model, optimizer, manifest, batch_hash, previous):
        self.root, self.spec, self.model, self.optimizer = root,spec,model,optimizer
        self.manifest, self.batch_hash = manifest,batch_hash
        self.attempt = new_attempt(root)
        self.started, self.training_seconds, self.evaluation_seconds = time.perf_counter(),0.,0.
        self.last = self.best = None
        self.status = {"run_id":spec["run_id"],"attempt":self.attempt.name,"state":"running",
                       "started_utc":now(),"last_step":None}
        if previous is not None:
            self.restore(*previous)
        self.save_status()

    @property
    def curve(self):
        return self.attempt/"curve.jsonl.gz"

    def save_status(self):
        write_json(self.attempt/"status.json",self.status)

    def restore(self, old, pointer):
        step = pointer["step"]
        previous = packet(checkpoint_path(old,step))
        comparable = {key:value for key,value in previous["spec"].items() if key != "steps"}
        if (comparable != {key:value for key,value in self.spec.items() if key != "steps"}
                or previous["freeze_id"] != self.manifest["freeze_id"] or previous["next_batch"] != step
                or previous["batch_hash"] != self.manifest["batch_hashes"][str(self.spec["seed"])][str(previous["spec"]["steps"])]):
            raise ValueError("The resume packet differs from the frozen trajectory")
        self.model.load_state_dict(previous["model"])
        self.optimizer.load_state_dict(previous["adam"])
        if step and optimizer_updates(self.optimizer.adam) != step:
            raise ValueError("Adam counters disagree with the resumed step")
        rows = [r for r in curve_rows(old/"curve.jsonl.gz") if r["step"] <= step]
        self.last = rows[-1]
        self.best = min(rows,key=lambda row:row["validation"]["loss"])
        if self.last != previous["metrics"] or self.best["step"] != pointer["best"]:
            raise ValueError("No consistent curve and validation record for resume")
        self.best_packet=packet(checkpoint_path(old,pointer["best"]))
        self.training_seconds,self.evaluation_seconds = (self.last[key] for key in ("training_seconds","evaluation_seconds"))
        self.started -= self.last["wall_seconds"]
        with gzip.open(self.curve,"wt",compresslevel=3) as stream:
            stream.writelines(json.dumps(r,allow_nan=False)+"\n" for r in rows)
        for item in (old/"checkpoints").glob("*.pt"):
            if int(item.stem)<=step:
                (self.attempt/"checkpoints"/item.name).hardlink_to(item)
        write_json(self.attempt/"resume.json",pointer)
        self.status.update(resumed_from=str(old),last_step=step)

    def snapshot(self, record):
        return {"format":FORMAT,"freeze_id":self.manifest["freeze_id"],"spec":self.spec,
                "source_revision":self.manifest["source_revision"],
                "split_hash":self.manifest["data"]["partitions"]["train"]["hashes"]["pairs"],
                "batch_hash":self.batch_hash,"next_batch":record["step"],
                "random_streams":{"real_init":self.spec["seed"], "left_init":self.spec["seed"]+2_000_000,
                                  "right_init":self.spec["seed"]+3_000_000,
                                  "batch_seed":self.spec["seed"]+1_000_000},
                "model":copy_tensors(self.model.state_dict()),"adam":copy_tensors(self.optimizer.state_dict()),
                "metrics":record,"best_step":self.best["step"],
                "best_validation":self.best["validation"],"best_path":f"checkpoints/{self.best['step']:06d}.pt"}

    def fail(self, step, reason):
        self.status.update(state="failed",first_failed_step=step, ended_utc=now(),reason=reason)
        self.save_status()

    def log(self, step, observations, data, probe_ids, config, device):
        begin = time.perf_counter()
        save_step = step in checkpoints(self.spec,config)
        with torch.no_grad():
            finite = torch.stack([torch.isfinite(p).all() for p in self.model.parameters()]).all().item()
        if not finite or (observations is not None and not np.isfinite(observations).all()):
            bad = np.flatnonzero(~np.isfinite(observations).all(axis=1)) if observations is not None else []
            self.fail(step-len(observations)+int(bad[0])+1 if len(bad) else step,"Nonfinite loss, gradient or parameter")
            return False
        values = {name:evaluate(self.model,split,detailed=save_step) for name,split in data.items()}
        if not all(math.isfinite(value["loss"]) for value in values.values()):
            self.fail(step,"Nonfinite deterministic evaluation")
            return False
        metrics = {"step":step, **values,"optimizer_updates":step,"examples":step*self.spec["batch_size"],
                   "estimated_flops":self.spec["estimated_step_flops"]*step}
        if observations is not None:
            metrics.update(minibatch_loss=float(observations[:,0].mean()),
                           gradient_norm_mean=float(observations[:,1].mean()),
                           gradient_norm_max=float(observations[:,1].max()))
        if save_step:
            metrics["mechanism"] = diagnostic(self.model,self.optimizer,data,probe_ids,self.spec,config)
        if device.type == "cuda":
            metrics["gpu_allocated_peak_bytes"] = torch.cuda.max_memory_allocated(device)
            metrics["gpu_reserved_peak_bytes"] = torch.cuda.max_memory_reserved(device)
        self.evaluation_seconds += time.perf_counter()-begin
        metrics.update(training_seconds=self.training_seconds, evaluation_seconds=self.evaluation_seconds,
                       wall_seconds=time.perf_counter()-self.started)
        self.last = metrics
        if self.best is None or metrics["validation"]["loss"] < self.best["validation"]["loss"]:
            self.best = metrics
            self.best_packet = self.snapshot(metrics)
        with gzip.open(self.curve,"at",compresslevel=3) as stream:
            stream.write(json.dumps(metrics,allow_nan=False)+"\n")
        self.status["last_step"] = step
        if save_step:
            best_path = checkpoint_path(self.attempt,self.best["step"])
            if not best_path.is_file():
                save_atomic(self.best_packet,best_path)
            if self.best["step"] != step:
                save_atomic(self.snapshot(metrics),checkpoint_path(self.attempt,step))
            write_json(self.attempt/"resume.json",{"step":step,"best":self.best["step"]})
            self.save_status()
            print(f"{self.spec['run_id']} step={step} wall={metrics['wall_seconds']:.2f}s",flush=True)
        return True

    def finish(self):
        if optimizer_updates(self.optimizer.adam) != self.spec["steps"]:
            raise ValueError("Unexpected number of Adam updates")
        self.status.update(state="trained",ended_utc=now())
        self.save_status()
        write_json(self.root/"trained.json",{**self.spec,"attempt":self.attempt.name,"terminal":self.last,"best":self.best,
                   "curve":str(self.curve.relative_to(self.root)),"batch_hash":self.batch_hash,
                   "end_to_end_seconds":time.perf_counter()-self.started})


def run_interval(engines, streams, orders, start, end, active, device):
    if streams is None:
        return [engine.run(order[start:end]).detach().cpu().numpy() if on else None
                for engine,order,on in zip(engines,orders,active,strict=True)]
    base=torch.cuda.current_stream(device)
    results=[]
    for engine,stream,order,on in zip(engines,streams,orders,active,strict=True):
        if not on:
            results.append(None)
            continue
        stream.wait_stream(base)
        with torch.cuda.stream(stream):
            results.append(engine.run(order[start:end]))
    for stream,value in zip(streams,results,strict=True):
        if value is not None:
            base.wait_stream(stream)
            value.record_stream(base)
    return [r.detach().cpu().numpy() if r is not None else None for r in results]


def fit_group(root, destination, entries, config, manifest, device, mode):
    specs, previous = zip(*entries,strict=True)
    task=specs[0]["task"]
    data=fit_data(root,task,device)
    probe_ids=manifest["data"]["probe_pairs"]
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    models=[build_model(spec,device) for spec in specs]
    optimizers=[IntrinsicAdam(model,config,device) for model in models]
    engines=[Engine(model,optimizer,data["train"],device,mode,graph_steps=10)
             for model,optimizer in zip(models,optimizers,strict=True)]
    streams=[torch.cuda.Stream(device=device) for _ in engines] if mode=="graph" else None
    orders,records=[],[]
    for spec,model,opt,old in zip(specs,models,optimizers,previous,strict=True):
        order=batch_order(config,len(data["train"][0]),spec["seed"],spec["steps"])
        fingerprint=batch_digest(order)
        if fingerprint != manifest["batch_hashes"][str(spec["seed"])][str(spec["steps"])]:
            raise ValueError("Minibatch hash differs from the freeze")
        orders.append(order.to(device))
        records.append(Recorder(destination/spec["run_id"],spec,model,opt,manifest,fingerprint,old))
    initial,={old[1]["step"] if old else 0 for old in previous}
    active=[True]*len(records)
    if not any(previous):
        active=[r.log(0,None,data,probe_ids,config,device) for r in records]
    last=initial
    for step in schedule(specs[0],config):
        if step<=initial or not any(active):
            continue
        start=time.perf_counter()
        observations=run_interval(engines,streams,orders,last,step,active,device)
        elapsed=time.perf_counter()-start
        for i,(r,measurement) in enumerate(zip(records,observations,strict=True)):
            if active[i]:
                r.training_seconds += elapsed
                active[i]=r.log(step,measurement,data,probe_ids,config,device)
        last=step
    for r,on in zip(records,active,strict=True):
        if on:
            r.finish()


def current_status(folder):
    if (folder/"trained.json").is_file():
        return "trained"
    states=sorted(folder.glob("attempt-*/status.json"))
    return read_json(states[-1])["state"] if states else "planned"


def run_grid(root, destination, specs, manifest, device, mode, group_size, continuation=None):
    destination.mkdir(parents=True,exist_ok=True)
    batches=defaultdict(list)
    for spec in specs:
        folder=destination/spec["run_id"]
        if current_status(folder) in ("trained","failed"):
            continue
        previous=resume_point(folder)
        if previous is None and continuation is not None:
            previous=resume_point(continuation/spec["run_id"])
            if previous is None or previous[1]["step"] != manifest["config"]["steps"]:
                continue
        batches[spec["task"],spec["group"],spec["width"],previous[1]["step"] if previous else -1].append((spec,previous))
    for batch in batches.values():
        for i in range(0,len(batch),group_size):
            fit_group(root,destination,batch[i:i+group_size],manifest["config"],manifest,device,mode)
