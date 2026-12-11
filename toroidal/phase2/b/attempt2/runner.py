"""Independent GPU streams, exact continuation, and atomic factorial packets."""

from collections import defaultdict
import gzip
import json
import math
import time

import numpy as np
import torch

from toroidal.attempt2.checkpoint import copy_tensors, save_atomic
from toroidal.attempt2.train import optimizer_updates
from toroidal.phase2.b.metrics import evaluate
from toroidal.phase2.b.optimization import Engine
from toroidal.phase2.b.runner import Recorder as HistoricalRecorder
from toroidal.phase2.b.runner import checkpoint_path, packet, resume_point, run_interval
from .data import FITTING, fit_partition
from .model import FactorialAdam
from .protocol import (FORMAT, batch_hash, build_model, execution_cells, now, read_json, stream, write_json)


class Recorder(HistoricalRecorder):
    def snapshot(self, record):
        saved = super().snapshot(record)
        saved.update(format=FORMAT, panel=self.spec["panel"], factors={key:self.spec[key] for key in ("F","O")},
                     config=self.manifest["config"], temporary_increment_policy="zero_before_every_adam_step",
                     last_tangent_increment=copy_tensors(self.optimizer.increments))
        return saved

    def restore(self, old, pointer):
        saved = packet(checkpoint_path(old,pointer["step"]))
        if (saved["format"]!=FORMAT or saved["panel"]!=self.spec["panel"]
                or saved["config"]!=self.manifest["config"]
                or saved["split_hash"]!=self.manifest["data"]["partitions"]["train"]["hashes"]["pairs"]):
            raise ValueError("Attempt 2 checkpoint identity does not match the frozen panel")
        super().restore(old,pointer)

    def log(self, step, observations, data, config, device):
        start = time.perf_counter()
        with torch.no_grad():
            finite = torch.stack([torch.isfinite(p).all() for p in self.model.parameters()]).all().item()
        if not finite or (observations is not None and not np.isfinite(observations).all()):
            bad = np.flatnonzero(~np.isfinite(observations).all(axis=1)) if observations is not None else []
            first = step-len(observations)+int(bad[0])+1 if len(bad) else step
            self.fail(first,"Nonfinite model parameter or minibatch loss/coordinate-gradient norm")
            return False
        values = {name:evaluate(self.model,split) for name,split in data.items()}
        if not all(math.isfinite(row["loss"]) for row in values.values()):
            self.fail(step,"Nonfinite full train or validation loss")
            return False
        self.evaluation_seconds += time.perf_counter()-start
        row = {"step":step,**values,"optimizer_updates":step,
               "examples":step*self.spec["batch_size"],"estimated_flops":step*self.spec["estimated_step_flops"],
               "training_seconds":self.training_seconds,"evaluation_seconds":self.evaluation_seconds,
               "wall_seconds":time.perf_counter()-self.started}
        if observations is not None:
            row["minibatch_loss"] = float(observations[:,0].mean())
            row["gradient_norm_max"] = float(observations[:,1].max())
        if device.type=="cuda":
            row.update(gpu_allocated_peak_bytes=torch.cuda.max_memory_allocated(device),
                       gpu_reserved_peak_bytes=torch.cuda.max_memory_reserved(device))
        self.last = row
        if self.best is None or row["validation"]["loss"]<self.best["validation"]["loss"]:
            self.best = row
            self.best_packet = self.snapshot(row)
        with gzip.open(self.curve,"at",compresslevel=3) as file:
            file.write(json.dumps(row,allow_nan=False)+"\n")
        self.status["last_step"] = step
        if step in config["milestones"]:
            best = checkpoint_path(self.attempt,self.best["step"])
            if not best.is_file():
                save_atomic(self.best_packet,best)
            if self.best["step"]!=step:
                save_atomic(self.snapshot(row),checkpoint_path(self.attempt,step))
            write_json(self.attempt/"resume.json",{"step":step,"best":self.best["step"]})
            self.save_status()
            print(f"{self.spec['run_id']} step={step} wall={row['wall_seconds']:.2f}s",flush=True)
        return True

    def finish(self):
        if optimizer_updates(self.optimizer.adam)!=self.spec["steps"]:
            raise ValueError("Unexpected Adam step counters")
        result = {**self.spec,"attempt":self.attempt.name,"terminal":self.last,"best":self.best,
                  "curve":str(self.curve.relative_to(self.root)),"batch_hash":self.batch_hash,
                  "end_to_end_seconds":time.perf_counter()-self.started}
        write_json(self.root/"trained.json",result)
        self.status.update(state="trained",ended_utc=now())
        self.save_status()


def status(run):
    if (run/"trained.json").is_file():
        return "trained"
    files = sorted(run.glob("attempt-*/status.json"))
    if not files:
        return "planned"
    state = read_json(files[-1])["state"]
    return "interrupted" if state=="trained" else state


def schedule(config):
    last = config["steps"]
    return sorted({0,last,*config["milestones"],*range(0,last,config["log_every"])})


def fit_group(root, rows, manifest, device, mode, cache, graph_steps=10):
    c = manifest["config"]
    panels = {item["panel"]:item for item in manifest["panels"]}
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    records,engines,orders,data = [],[],[],[]
    starts = set()
    for row,old in rows:
        panel = panels[row["panel"]]
        model = build_model(row,device)
        opt = FactorialAdam(model,row["O"],c,device)
        ds = {name:fit_partition(root,row["panel"],name,row["task"],device) for name in FITTING}
        order = stream(panel,c,cache)
        fingerprint = batch_hash(order)
        if fingerprint!=panel["batch_hash"]:
            raise ValueError(f"Frozen minibatches differ for panel {row['panel']}")
        subset = {**manifest,"data":{"partitions":panel["splits"]},
                  "batch_hashes":{str(row["seed"]):{str(c["steps"]):fingerprint}}}
        records.append(Recorder(root/"runs"/row["run_id"],row,model,opt,subset,fingerprint,old))
        engines.append(Engine(model,opt,ds["train"],device,mode,graph_steps=graph_steps))
        orders.append(order.to(device))
        data.append(ds)
        starts.add(old[1]["step"] if old else -1)
    initial, = starts
    streams = [torch.cuda.Stream(device=device) for _ in engines] if mode=="graph" else None
    active = [True]*len(records)
    if initial<0:
        active = [r.log(0,None,ds,c,device) for r,ds in zip(records,data,strict=True)]
    last = max(initial,0)
    for step in schedule(c):
        if step<=last or not any(active):
            continue
        start = time.perf_counter()
        observations = run_interval(engines,streams,orders,last,step,active,device)
        elapsed = time.perf_counter()-start
        for i,(r,values,ds) in enumerate(zip(records,observations,data,strict=True)):
            if active[i]:
                r.training_seconds += elapsed
                active[i] = r.log(step,values,ds,c,device)
        last = step
    for r,on in zip(records,active,strict=True):
        if on:
            r.finish()


def train(root, plan, manifest, device, cache):
    execution = manifest["execution"]
    for cell in execution_cells(manifest["config"],plan,execution["group_size"]):
        pending = defaultdict(list)
        for row in cell:
            location = root/"runs"/row["run_id"]
            if status(location) in ("trained","failed"):
                continue
            old = resume_point(location)
            pending[old[1]["step"] if old else -1].append((row,old))
        for specs in pending.values():
            started = time.perf_counter()
            fit_group(root,specs,manifest,device,execution["mode"],cache,execution["graph_steps"])
            sample = specs[0][0]
            print(f"{sample['task']} {sample['arm']} {len(specs)} independent runs resolved in "
                  f"{time.perf_counter()-started:.1f}s",flush=True)
