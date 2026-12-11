"""Verify terminal inventory, complete optimizer states and portable packet hashes."""

import hashlib

from toroidal.attempt2.analyze import write_csv
from toroidal.phase2.b.runner import checkpoint_path, curve_rows, packet
from .protocol import FORMAT, build_model, read_json, state_hash, write_json
from .runner import schedule, status


def digest_file(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def verify_adam(saved, step, row, config):
    optimizer = saved["adam"]
    groups = optimizer["param_groups"]
    assert [g["basis"] for g in groups]==["real","left_trivialized" if row["O"] else "coordinates"]
    assert len(groups[0]["params"])==18 and len(groups[1]["params"])==2
    moments = optimizer["state"]
    ids = [p for group in groups for p in group["params"]]
    assert len(moments)==len(ids)*int(step>0)
    for group in groups:
        assert tuple(group["betas"])==tuple(config["betas"])
        assert group["lr"]==config["lr"] and group["eps"]==config["eps"] and group["weight_decay"]==0
    for value in moments.values():
        assert int(value["step"])==step
        assert all(value[field].isfinite().all() for field in ("exp_avg","exp_avg_sq"))
    if step:
        assert all(tuple(moments[i]["exp_avg"].shape)==(125,5) for i in groups[1]["params"])


def audit(root, plans, manifest):
    rows, indexed, completed, failures = [],[],[],[]
    panels = {p["panel"]:p for p in manifest["panels"]}
    config = manifest["config"]
    for spec in plans:
        path = root/"runs"/spec["run_id"]
        outcome = status(path)
        if outcome not in ("trained","failed"):
            raise ValueError(f"Test gate closed because {spec['run_id']} is {outcome}")
        panel = panels[spec["panel"]]
        record = None
        if outcome=="trained":
            record = read_json(path/"trained.json")
            curve = curve_rows(path/record["curve"])
            assert [r["step"] for r in curve]==schedule(config)
            assert all("test" not in r and r["step"]==r["optimizer_updates"]
                       and r["examples"]==r["step"]*config["batch_size"] for r in curve)
            assert curve[-1]==record["terminal"]
            assert min(curve,key=lambda r:r["validation"]["loss"])==record["best"]
            needed = {*config["milestones"],record["best"]["step"]}
            assert all(checkpoint_path(path/record["attempt"],step).is_file() for step in needed)
            curve_index = {r["step"]:r for r in curve}
            completed.append(record)
        else:
            failed = read_json(sorted(path.glob("attempt-*/status.json"))[-1])
            failures.append({**spec,**failed})
        rows.append({**spec,"state":outcome,"failure_reason":failures[-1]["reason"] if outcome=="failed" else None,
                     "attempt":record["attempt"] if record else failures[-1]["attempt"]})
        for attempt in sorted(path.glob("attempt-*")):
            attempt_status = read_json(attempt/"status.json")["state"]
            for artifact in sorted((attempt/"checkpoints").glob("*.pt")):
                saved = packet(artifact)
                step = int(artifact.stem)
                assert saved["format"]==FORMAT and saved["freeze_id"]==manifest["freeze_id"]
                assert saved["source_revision"]==manifest["source_revision"]
                assert saved["panel"]==spec["panel"] and saved["spec"]==spec and saved["config"]==config
                assert saved["batch_hash"]==panel["batch_hash"]
                assert saved["split_hash"]==panel["splits"]["train"]["hashes"]["pairs"]
                assert saved["next_batch"]==step==saved["metrics"]["step"]
                assert saved["factors"]=={f:spec[f] for f in ("F","O")}
                assert len(saved["last_tangent_increment"])==2*spec["O"]
                assert all(t.shape==(125,5) and t.isfinite().all() for t in saved["last_tangent_increment"])
                assert (attempt/saved["best_path"]).is_file() and saved["best_step"]<=step
                assert sum(x.numel() for x in saved["model"].values())==spec["parameter_count"]
                assert all(x.isfinite().all() for x in saved["model"].values())
                verify_adam(saved,step,spec,config)
                if step==0:
                    model = build_model(spec)
                    model.load_state_dict(saved["model"])
                    assert state_hash(model)==panel["initialization_hashes"][spec["task"]]
                roles = []
                if step==0:
                    roles.append("initialization")
                if step in config["milestones"]:
                    roles.append("milestone")
                if record and attempt.name==record["attempt"]:
                    assert saved["metrics"]==curve_index[step]
                    if step==config["steps"]:
                        roles.append("terminal")
                    if step==record["best"]["step"]:
                        roles.append("validation_selected")
                relative = str(artifact.relative_to(root))
                indexed.append({**{key:spec[key] for key in ("run_id","panel","task","arm","F","O","seed")},
                                "attempt":attempt.name,"attempt_status":attempt_status,"step":step,
                                "optimizer_updates":step,"roles":";".join(roles or ["archived"]),
                                "weights_path":relative,"adam_path":relative,"rng_path":relative,
                                "bytes":artifact.stat().st_size,"sha256":digest_file(artifact),
                                "resume_available":True,"batch_hash":saved["batch_hash"]})
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    write_csv(out/"checkpoint-index.csv",indexed)
    write_csv(out/"status.csv",rows)
    write_json(out/"audit.json",{"freeze_id":manifest["freeze_id"],"scheduled":len(plans),"trained":len(completed),
                                 "failed":len(failures),"checkpoint_count":len(indexed),"failures":failures})
    return completed,failures
