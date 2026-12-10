"""Separate frozen-encoder probes for the verified Attempt 2 seed-253 archive."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from toroidal.attempt2.analyze import write_csv
from toroidal.attempt2.checkpoint import copy_tensors, save_atomic
from toroidal.attempt2.metrics import evaluate, validation_improves
from toroidal.attempt2.train import StepEngine, make_optimizer, optimizer_updates, runtime
from toroidal.data import examples, split_digest
from toroidal.model import AdditionNet, periodic_features
from .analyze import hash_file
from .model import degree_block
from .protocol import batch_digest, batch_indices, now, read_json, write_json


PROBES = ("degree_one", "exact_degree_four", "trainable_degree_four", "harmonic_decoder_h1_to_h4")


class FrozenEncoder(nn.Module):
    def __init__(self, arm, state, width, seed):
        super().__init__()
        backbone = AdditionNet(1, 1, width, 3, 97, seed)
        self.register_buffer("operand_a", state["encoder_a.weight"].clone())
        self.register_buffer("operand_b", state["encoder_b.weight"].clone())
        self.arm = arm
        self.blocks = backbone.blocks if arm != "exact_degree_four" else nn.ModuleList()
        self.decoder = backbone.decoder
        if arm == "harmonic_decoder_h1_to_h4":
            self.decoder = nn.Linear(8,97)
            generator = torch.Generator().manual_seed(seed+5000000)
            nn.init.normal_(self.decoder.weight, generator=generator)
            nn.init.zeros_(self.decoder.bias)

    def forward(self, pairs):
        z = F.embedding(pairs[:,0],self.operand_a)+F.embedding(pairs[:,1],self.operand_b)
        if self.arm == "exact_degree_four":
            z = z*4
        for i, block in enumerate(self.blocks):
            z = degree_block(block,z,4) if i == 0 and self.arm == "trainable_degree_four" else block(z)
        if self.arm == "harmonic_decoder_h1_to_h4":
            turns = torch.arange(1,5,device=z.device,dtype=z.dtype) * z
            phases = 2*math.pi*turns
            features = torch.stack((phases.cos(),phases.sin()),dim=-1).flatten(1)/(2*math.pi)
        else:
            features = periodic_features(z,1)
        return self.decoder(features)


def verified_source(source, run_id, split, device):
    manifest = read_json(source/"manifest.json")
    if manifest["split_hash"] != split_digest(split):
        raise ValueError("The archive and current split differ")
    folder = source/"runs"/run_id
    recorded = read_json(folder/"trained.json")
    path = folder/recorded["terminal_checkpoint"]
    relative = str(path.relative_to(source))
    with (source/"analysis/checkpoint-index.csv").open() as stream:
        item = next((row for row in csv.DictReader(stream) if row["weights_path"] == relative),None)
    if item is None or item["weight_sha256"] != hash_file(path):
        raise ValueError("No exact hash match in the Attempt 2 archive index")
    if (recorded["task"],recorded["d"],recorded["k"],recorded["seed"]) != ("modular",1,1,253):
        raise ValueError("Checkpoint geometry or seed does not match the specified source")
    old_eval = read_json(source/"evaluation-all.json")
    original = next(row for row in old_eval["runs"] if row["run_id"] == run_id)
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = AdditionNet(1,1,recorded["width"],3,97,253).to(device)
    model.load_state_dict(state)
    metrics = {label:evaluate(model,examples(split[label],"modular",device))
               for label in ("train","validation","test")}
    references = {**recorded["terminal"],"test":original["test"]["terminal"]}
    for label,result in metrics.items():
        if (abs(result["loss"]-references[label]["loss"]) > 5e-5
                or result["accuracy"] != references[label]["accuracy"]):
            raise ValueError(f"Original {label} predictions failed the archive metric regression")
    return state, recorded["width"], {"run_id":run_id,"path":str(path),"sha256":item["weight_sha256"],
                                      "original_recomputed":metrics}


def fit_one(out, arm, seed, config, data, initial, width, device):
    name = f"{arm}-s{seed}"
    target = out/name
    target.mkdir(exist_ok=True)
    if (target/"trained.json").is_file():
        return read_json(target/"trained.json")
    attempt = target/f"attempt-{len(list(target.glob('attempt-*')))+1:03d}"
    attempt.mkdir()
    model = FrozenEncoder(arm,initial,width,seed).to(device)
    rate = config["optimizer"]["lr"]
    optimizer = make_optimizer(model,config["optimizer"],rate,device)
    engine = StepEngine(model,optimizer,data["train"],device,"graph" if device.type=="cuda" else "eager")
    total = config["intervention"]["steps"]
    order = batch_indices(len(data["train"][0]),config["batch_size"],total,seed)
    checkpoint_rows,best,previous = [],None,0
    for step in range(0,total+1,200):
        if step:
            norm = engine.run(order[previous:step]).detach().cpu().numpy()
            if not np.isfinite(norm).all():
                failed = {"arm":arm,"seed":seed,"failed":True,
                          "first_nonfinite_update":previous+int(np.flatnonzero(~np.isfinite(norm))[0])+1}
                write_json(target/"trained.json",failed)
                return failed
        record = {"step":step,"train":evaluate(model,data["train"]),"validation":evaluate(model,data["validation"])}
        with (attempt/"curve.jsonl").open("a") as stream:
            stream.write(json.dumps(record,allow_nan=False)+"\n")
        if step in (0,total) or validation_improves(record,best):
            save_atomic({"model":copy_tensors(model.state_dict()),"adam":copy_tensors(optimizer.state_dict()),
                         "next_batch_index":step,"batch_digest":batch_digest(order),"metrics":record},
                        attempt/f"{step:05d}.pt")
            checkpoint_rows.append(step)
        if validation_improves(record,best):
            best=record
        previous=step
    assert optimizer_updates(optimizer)==total
    result={"arm":arm,"seed":seed,"failed":False,"steps":total,"parameter_count":sum(p.numel() for p in model.parameters()),
            "decoder_features":model.decoder.in_features,"terminal":record,"best":best,"attempt":attempt.name,
            "checkpoint_steps":checkpoint_rows}
    write_json(target/"trained.json",result)
    print(f"Completed separate archive probe {name}",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--attempt2",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    root=args.root
    device=torch.device(args.device)
    runtime(device)
    config=read_json(root/"manifest.json")["config"]
    evaluation=read_json(root/"evaluation.json")
    assert len(evaluation["runs"])+len(evaluation["failures"])==evaluation["planned"]
    out=root/"intervention"
    out.mkdir(exist_ok=True)
    split=read_json(root/"split.json")
    try:
        state,width,identity=verified_source(args.attempt2,config["intervention"]["source_run"],split,device)
    except (FileNotFoundError,PermissionError,ValueError,StopIteration) as error:
        write_json(out/"results.json",{"status":"unavailable or failed identity check","reason":str(error)})
        return
    data={label:examples(split[label],"modular",device) for label in ("train","validation")}
    results=[fit_one(out,arm,seed,config,data,state,width,device)
             for arm in PROBES for seed in config["intervention"]["seeds"]]
    test=examples(split["test"],"modular",device)
    rows=[]
    for result in results:
        if result["failed"]:
            continue
        arm,seed=result["arm"],result["seed"]
        model=FrozenEncoder(arm,state,width,seed).to(device)
        row={key:result[key] for key in ("arm","seed","steps","parameter_count","decoder_features")}
        for endpoint in ("terminal","best"):
            metrics=result[endpoint]
            checkpoint=out/f"{arm}-s{seed}"/result["attempt"]/f"{metrics['step']:05d}.pt"
            model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["model"])
            result[f"{endpoint}_test"]=evaluate(model,test)
            row[f"{endpoint}_validation_step"]=metrics["step"]
            row[f"{endpoint}_validation_loss"]=metrics["validation"]["loss"]
            row[f"{endpoint}_test_loss"]=result[f"{endpoint}_test"]["loss"]
            row[f"{endpoint}_test_accuracy"]=result[f"{endpoint}_test"]["accuracy"]
        rows.append(row)
    write_json(out/"results.json",{"status":"complete","archived_source":identity,"results":results,"finished_at_utc":now()})
    write_csv(out/"per_run.csv",rows)


if __name__=="__main__":
    main()
