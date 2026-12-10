"""Audit the frozen sweep and analyze both baseline contrast families."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

from toroidal.attempt2.analyze import holm, interval, write_csv
from .protocol import log_steps, read_json, work_counts, write_json
from .runner import packet, step_path


TASKS = {"modular": "Modular addition", "integer": "Ordinary addition"}
PALETTE = {"E00": "#292f36", "F06": "#227761", "S00": "#ad5929"}
BLUE = "#245c93"


def read_curve(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def adam_steps(state, step, lr):
    assert all(group["lr"] == lr and group["weight_decay"] == 0
               and tuple(group["betas"]) == (.9,.999) and group["eps"] == 1e-8
               for group in state["param_groups"])
    count = sum(len(g["params"]) for g in state["param_groups"])
    saved = state["state"]
    if step:
        assert len(saved) == count
        assert all(int(m["step"].item()) == step and all(m[key].isfinite().all().item()
                   for key in ("exp_avg", "exp_avg_sq")) for m in saved.values())
    else:
        assert not saved


def audit(root, manifest, evaluation):
    config = manifest["config"]
    plan = read_json(root / "plan.json")
    ids = {r["run_id"] for r in plan}
    completed = {r["run_id"] for r in evaluation["runs"]}
    failed = {r["run_id"] for r in evaluation["failures"]}
    assert len(ids) == evaluation["planned"] and ids == completed | failed and not completed & failed
    assert manifest["freeze_id"] == evaluation["freeze_id"]
    curves, index = {}, []
    for run in evaluation["runs"]:
        logical = root / "runs" / run["run_id"]
        curve = read_curve(logical / run["curve_path"])
        assert [point["step"] for point in curve] == log_steps(config)
        assert not any("test" in point for point in curve)
        by_step = {row["step"]: row for row in curve}
        best_by_step = {}
        candidate = curve[0]
        for point in curve:
            if point["validation"]["loss"] < candidate["validation"]["loss"]:
                candidate = point
            best_by_step[point["step"]] = candidate
        best = min(curve, key=lambda row: row["validation"]["loss"])
        assert best == run["best"] and curve[-1] == run["terminal"]
        curves[run["run_id"]] = curve
        assert run["stream_ids"]["batch_hash"] == manifest["batch_hashes"][str(run["seed"])]
        if run["learned"]:
            assert run["stream_ids"]["degree_hash"] == manifest["degree_hashes"][str(run["seed"])]
            last = 0
            for path in sorted((logical / run["attempt"] / "trajectory").glob("*.npz")):
                with np.load(path) as arrays:
                    steps, degree, layers = [arrays[key] for key in ("step","degrees","layer")]
                    np.testing.assert_array_equal(steps,np.arange(last+1, steps[-1]+1))
                    assert degree.shape == (len(steps),3) and degree.dtype == np.int8 and abs(degree).max() <= 4
                    selected = steps > config["search"]["warmup"]
                    np.testing.assert_array_equal(layers,np.where(
                        selected,(steps-config["search"]["warmup"]-1)%3,-1))
                    assert arrays["conditional_losses"].shape == (len(steps),9)
                    assert np.isfinite(arrays["conditional_losses"][selected]).all()
                    last = int(steps[-1])
            assert last == config["stopping"]["steps"]
        for row in curve:
            assert all(row[name] == count for name,count in work_counts(run,row["step"],config).items())
        assert sum(r["gradient_norm"]["updates"] for r in curve[1:]) == config["stopping"]["steps"]
        for attempt in sorted(logical.glob("attempt-*")):
            status = read_json(attempt / "status.json")
            for artifact in sorted((attempt / "checkpoints").glob("*.pt")):
                item = packet(artifact)
                step = item["step"]
                assert int(artifact.stem) == item["next_batch_index"] == step
                assert item["freeze_id"] == manifest["freeze_id"]
                assert item["stream_ids"] == run["stream_ids"]
                assert item["spec"]["run_id"] == run["run_id"]
                assert item["model"]["encoder_a.weight"].shape[0] == item["model"]["encoder_b.weight"].shape[0] == 97
                assert (attempt / item["best_path"]).is_file() and item["best_validation_step"] <= step
                if attempt.name == run["attempt"]:
                    assert item["metrics"] == by_step[step]
                    best_row = best_by_step[step]
                    assert item["best_validation_record"] == best_row and item["best_validation_step"] == best_row["step"]
                assert item["map_degrees"] == item["metrics"]["map_degrees"]
                adam_steps(item["backbone_adam"], step, config["optimizer"]["lr"])
                assert len(item["degree_adam"]) == (3 if run["learned"] else 0)
                if run["learned"]:
                    choice = item["metrics"]["selection"]
                    logits = np.asarray([item["selection"][f"alpha.{l}"].numpy() for l in range(3)])
                    np.testing.assert_array_equal(logits,np.asarray(choice["logits"],dtype=logits.dtype))
                    np.testing.assert_array_equal(logits.argmax(axis=1)-4,item["map_degrees"])
                else:
                    assert item["selection"] is None and item["map_degrees"] == run["fixed_degrees"]
                for state,count in zip(item["degree_adam"],
                                       work_counts(run,step,config)["degree_updates"] if run["learned"] else (),
                                       strict=True):
                    adam_steps(state,count,config["search"]["lr"])
                roles = []
                if step == 0:
                    roles.append("initialization")
                if step in config["milestones"]:
                    roles.append("milestone")
                if attempt.name == run["attempt"] and step == config["stopping"]["steps"]:
                    roles.append("terminal")
                if attempt.name == run["attempt"] and step == best["step"]:
                    roles.append("validation_selected")
                relative = str(artifact.relative_to(root))
                index.append({**{key: run[key] for key in ("run_id","arm","task","d","k","seed","fixed_degrees")},
                              "attempt": attempt.name, "attempt_status": status["state"], "step": step,
                              "map_degrees": item["map_degrees"], "roles": ";".join(roles or ["archived"]),
                              "weights_path": relative, "optimizer_path": relative, "rng_path": relative,
                              "bytes": artifact.stat().st_size, "sha256": hash_file(artifact),
                              "resume_state_available": True, "batch_digest": item["stream_ids"]["batch_hash"]})
        required = set(config["milestones"]) | {0, best["step"], config["stopping"]["steps"]}
        assert all(step_path(logical / run["attempt"],step).is_file() for step in required)

    # Failed attempts still retain intact packets and are surfaced in the archive.
    for status in evaluation["failures"]:
        run = next(item for item in plan if item["run_id"] == status["run_id"])
        for path in sorted((root/"runs"/run["run_id"]).glob("attempt-*/checkpoints/*.pt")):
            item = packet(path)
            relative = str(path.relative_to(root))
            index.append({**{key: run[key] for key in ("run_id","arm","task","d","k","seed","fixed_degrees")},
                          "attempt": path.parents[1].name, "attempt_status": "failed", "step": item["step"],
                          "map_degrees": item["map_degrees"], "roles": "initialization" if item["step"] == 0 else "archived",
                          "weights_path": relative, "optimizer_path": relative, "rng_path": relative,
                          "bytes": path.stat().st_size, "sha256": hash_file(path),
                          "resume_state_available": True, "batch_digest": item["stream_ids"]["batch_hash"]})
    return curves, index


def flatten(runs):
    rows = []
    for run in runs:
        row = {key: run[key] for key in ("run_id","task","arm","d","k","seed","width","parameter_count",
                                        "fixed_degrees","fixed_product","end_to_end_seconds")}
        for endpoint in ("terminal","best"):
            point = run[endpoint]
            for name in ("step","classifier_weight_norm","map_degrees","map_product"):
                row[f"{endpoint}_{name}"] = point[name]
            for split, data in (("train",point["train"]),("validation",point["validation"]),
                                ("test",run["test"][endpoint])):
                for metric in ("loss","accuracy","margin_mean","logit_rms"):
                    row[f"{endpoint}_{split}_{metric}"] = data[metric]
        row.update({k: run["terminal"].get(k) for k in ("estimated_flops","backbone_updates","examples_processed",
                                                       "sampled_backbone_forwards","backbone_backwards","conditional_alternatives",
                                                       "degree_backwards","training_seconds","gpu_allocated_peak_bytes",
                                                       "gpu_reserved_peak_bytes")})
        rows.append(row)
    return rows


def contrasts(config, per_run):
    index = {(r["task"],r["arm"],r["seed"]): r for r in per_run}
    summary, effects, sign = [], [], {}
    family, threshold = config["primary_family_size"], config["practical_gain"]
    for task in config["tasks"]:
        for base in ("E00","F06"):
            for arm in config["arms"]:
                if arm == "E00" or arm == base:
                    continue
                group = []
                for seed in config["seeds"]:
                    a,b = [index.get((task,name,seed)) for name in (base,arm)]
                    gain = None if a is None or b is None else a["terminal_test_loss"]-b["terminal_test_loss"]
                    effects.append({"task":task,"baseline":base,"arm":arm,"seed":seed,"terminal_gain":gain,
                                    "best_gain":None if gain is None else a["best_test_loss"]-b["best_test_loss"],
                                    "accuracy_gain":None if gain is None else b["terminal_test_accuracy"]-a["terminal_test_accuracy"],
                                    "status":"missing" if gain is None else "paired"})
                    if gain is not None:
                        group.append(gain)
                low,high = interval(group,family)
                l0,h0 = interval(group)
                category = ("insufficient pairs" if low is None else "harm" if high < 0 else
                            "meaningful gain" if low > threshold else "practical gain excluded" if high < threshold
                            else "inconclusive")
                key = (task,base,arm)
                non_ties = [value for value in group if value != threshold]
                if group:
                    sign[key] = stats.binomtest(sum(v > threshold for v in non_ties),len(non_ties),
                                              alternative="greater").pvalue if non_ties else 1.
                summary.append({"task":task,"baseline":base,"arm":arm,"planned_pairs":len(config["seeds"]),
                                "n":len(group),"gain":mean(group) if group else None,
                                "gain_sd":stdev(group) if len(group)>1 else None,
                                "gain_median":median(group) if group else None,"point_low":l0,"point_high":h0,
                                "simultaneous_low":low,"simultaneous_high":high,"classification":category})
    assert len(summary) == family
    adjusted = holm(sign,family)
    for row in summary:
        row["sign_p_holm"] = adjusted.get((row["task"],row["baseline"],row["arm"]))
    return summary,effects


def geometry_summaries(config, rows):
    output = []
    for task in config["tasks"]:
        for arm, degrees in config["arms"].items():
            group = [r for r in rows if r["task"] == task and r["arm"] == arm]
            values = {"task":task,"arm":arm,"fixed_degrees":degrees,"n":len(group),
                      "planned":len(config["seeds"]),"best_at_initialization":sum(r["best_step"] == 0 for r in group)}
            for field in ("terminal_test_loss","terminal_test_accuracy","best_test_loss","best_test_accuracy",
                          "parameter_count","estimated_flops","end_to_end_seconds","training_seconds",
                          "terminal_classifier_weight_norm","terminal_test_margin_mean","terminal_test_logit_rms"):
                values[field] = mean(r[field] for r in group) if group else None
            for threshold in (.50,.90,.99):
                values[f"fraction_ge_{threshold:g}"] = (mean(r["terminal_test_accuracy"] >= threshold for r in group)
                                                       if group else None)
            output.append(values)
    return output


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ticks(axis, order):
    axis.set_xticks(range(len(order)), order, rotation=45, ha="right")


def figures(out, config, summaries, per_run, gains, curves):
    order = list(config["arms"])
    fig, axes = plt.subplots(2,2,figsize=(11,6))
    for j, (task,title) in enumerate(TASKS.items()):
        for i,(field,label) in enumerate((("terminal_test_loss","Test cross-entropy (nats)"),
                                          ("terminal_test_accuracy","Test accuracy"))):
            axis = axes[i,j]
            for a,arm in enumerate(order):
                y = [r[field] for r in per_run if (r["task"],r["arm"]) == (task,arm)]
                axis.scatter(a+np.linspace(-.13,.13,len(y)),y,s=8,color=PALETTE.get(arm,BLUE),alpha=.62)
                if y:
                    axis.scatter(a,mean(y),marker="_",s=130,color=PALETTE.get(arm,BLUE))
            axis.set(title=title if i==0 else "",ylabel=label)
            ticks(axis,order)
    finish(fig,out/"terminal_endpoints.pdf")

    fig, axes=plt.subplots(2,2,figsize=(11,6))
    for j,(task,title) in enumerate(TASKS.items()):
        for i,control in enumerate(("E00","F06")):
            axis=axes[i,j]
            subset=[r for r in gains if r["task"]==task and r["baseline"]==control and r["simultaneous_low"] is not None]
            axis.axhline(0,color="#555",lw=.7)
            axis.axhline(config["practical_gain"],color=PALETTE["S00"],lw=.7,ls="--")
            for r in subset:
                x=order.index(r["arm"])
                y=r["gain"]
                for lo,hi,color in (("simultaneous_low","simultaneous_high","#a5adb9"),
                                    ("point_low","point_high",BLUE)):
                    axis.errorbar(x,y,yerr=[[max(0,y-r[lo])],[max(0,r[hi]-y)]],fmt="o",ms=3,capsize=2,color=color)
            axis.set(title=f"{title} vs {control}",ylabel="Paired terminal gain (nats)")
            ticks(axis,order)
    fig.legend(handles=[Line2D([],[],color=BLUE,label="Pointwise 95%"),
                        Line2D([],[],color="#a5adb9",label="Simultaneous 95%"),
                        Line2D([],[],color=PALETTE["S00"],ls="--",label="0.05-nat threshold")],
               loc="lower center",ncol=3,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.042,1,1))
    fig.savefig(out/"paired_gains.pdf")
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for i,(task,title) in enumerate(TASKS.items()):
        for j,metric in enumerate(("loss","accuracy")):
            axis=axes[i,j]
            for arm in order:
                group=[r for r in per_run if (r["task"],r["arm"])==(task,arm)]
                if group:
                    axis.scatter([r[f"terminal_test_{metric}"] for r in group],[r[f"best_test_{metric}"] for r in group],
                                 s=10,alpha=.6,color=PALETTE.get(arm,"#8c9eab"),label=arm if arm in PALETTE else None)
            limit=axis.get_xlim() if metric=="loss" else (0,1)
            axis.plot(limit,limit,ls="--",lw=.6,color="#777")
            axis.set(title=title if j==0 else "",xlabel=f"Terminal test {metric}",ylabel=f"Validation-selected test {metric}")
            axis.legend(frameon=False,fontsize=7)
    finish(fig,out/"terminal_vs_selected.pdf")

    aggregated = {}
    for task in config["tasks"]:
        for arm in order:
            group=[curves[r["run_id"]] for r in per_run if (r["task"],r["arm"])==(task,arm)]
            if not group:
                continue
            aggregated[task,arm]=[
                {"task":task,"arm":arm,"n":len(group),"step":p[0]["step"],"estimated_flops":p[0]["estimated_flops"],
                 "train_loss":mean(row["train"]["loss"] for row in p),
                 "validation_loss":mean(row["validation"]["loss"] for row in p),
                 "train_accuracy":mean(row["train"]["accuracy"] for row in p),
                 "validation_accuracy":mean(row["validation"]["accuracy"] for row in p),
                 "median_interval_gradient_max":median(row["gradient_norm"]["max"] for row in p) if p[0]["step"] else None}
                for p in zip(*group,strict=True)]
    write_csv(out/"mean_learning_curves.csv",[r for group in aggregated.values() for r in group])
    with PdfPages(out/"learning_and_resources.pdf") as pdf:
        for coord,xlabel,scale in (("step","Backbone updates",1),("estimated_flops","Estimated train GFLOPs",1e9)):
            fig,axes=plt.subplots(2,2,figsize=(10,6))
            for j,(task,title) in enumerate(TASKS.items()):
                for i,label in enumerate(("train","validation")):
                    axis=axes[i,j]
                    for arm in sorted(order,key=lambda x:x in PALETTE):
                        r=aggregated.get((task,arm),[])
                        if r:
                            axis.plot([z[coord]/scale for z in r],[z[f"{label}_loss"] for z in r],
                                      color=PALETTE.get(arm,"#aab7c6"),lw=1.25 if arm in PALETTE else .55,
                                      label=arm if arm in PALETTE else None)
                    axis.set(title=title if i==0 else "",xlabel=xlabel,ylabel=f"{label.title()} cross-entropy")
                    axis.legend(frameon=False,fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        for field,label,scale in (("parameter_count","Parameters",1),("estimated_flops","Estimated train GFLOPs",1e9),
                                  ("training_seconds","Training seconds",1),("end_to_end_seconds","End-to-end seconds",1),
                                  ("gpu_allocated_peak_bytes","GPU allocation (MiB)",2**20),
                                  ("terminal_classifier_weight_norm","Classifier weight norm",1),
                                  ("terminal_test_margin_mean","Test true-class margin",1),
                                  ("terminal_test_logit_rms","Test logit RMS",1)):
            fig,axes=plt.subplots(1,2,figsize=(10,3.6))
            for axis,(task,title) in zip(axes,TASKS.items(),strict=True):
                for i,arm in enumerate(order):
                    y=[r[field]/scale for r in per_run if (r["task"],r["arm"])==(task,arm) and r[field] is not None]
                    axis.scatter(i+np.linspace(-.13,.13,len(y)),y,s=7,color=PALETTE.get(arm,BLUE),alpha=.65)
                axis.set(title=title,ylabel=label)
                ticks(axis,order)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,3.6))
        for axis,(task,title) in zip(axes,TASKS.items(),strict=True):
            for arm in sorted(order,key=lambda x:x in PALETTE):
                rows=aggregated.get((task,arm),[])[1:]
                if rows:
                    axis.plot([r["step"] for r in rows],
                              [max(r["median_interval_gradient_max"],1e-12) for r in rows],
                              color=PALETTE.get(arm,"#aab7c6"),lw=1.25 if arm in PALETTE else .55,
                              label=arm if arm in PALETTE else None)
            axis.set(title=title,xlabel="Backbone updates",ylabel="Median interval gradient-norm maximum",yscale="log")
            axis.legend(frameon=False,fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    manifest,evaluation=[read_json(root/name) for name in ("manifest.json","evaluation.json")]
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    config=manifest["config"]
    curves,index=audit(root,manifest,evaluation)
    per_run=flatten(evaluation["runs"])
    contrasts_summary, paired=contrasts(config,per_run)
    summary=geometry_summaries(config,per_run)
    for name,rows in (("per_run",per_run),("summary",summary),("contrasts",contrasts_summary),
                      ("paired_seeds",paired),("checkpoint-index",index)):
        write_csv(out/f"{name}.csv",rows)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                         "axes.axisbelow":True,"grid.alpha":.16,"font.size":9,"pdf.fonttype":42})
    figures(out,config,summary,per_run,contrasts_summary,curves)
    write_json(out/"audit.json",{"planned":evaluation["planned"],"trained":len(per_run),
                                 "failed":len(evaluation["failures"]),"checkpoint_count":len(index),
                                 "paired_rows":len(paired),"complete_pairs":sum(r["status"]=="paired" for r in paired)})
    print(f"Verified {len(per_run)} runs and {len(index)} indexed Adam checkpoints",flush=True)


if __name__=="__main__":
    main()
