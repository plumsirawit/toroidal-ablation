"""Audit Phase II B and produce paired estimates, mechanism exports and reports."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from toroidal.attempt2.analyze import interval, write_csv
from toroidal.attempt2.report import copy_atomically
from .interpret import measure
from .protocol import FORMAT, checkpoints, read_json, schedule, write_json
from .runner import checkpoint_path, curve_rows, current_status, packet


BASELINES={"H3":"R3","H3xR2":"R5","H5":"R5"}
COLORS={"R3":"#323841","H3":"#207663","R5":"#737880","H3xR2":"#366da2","H5":"#a35830"}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_moments(saved,step,config):
    groups=saved["adam"]["param_groups"]
    assert [g["basis"] for g in groups]==["real","left_trivialized"]
    assert len(groups[1]["params"])==2
    for group in groups:
        assert group["lr"]==config["lr"] and group["eps"]==config["eps"] and group["weight_decay"]==0
        assert tuple(group["betas"])==tuple(config["betas"])
    moments=saved["adam"]["state"]
    assert len(moments)==sum(len(g["params"]) for g in groups)*int(step>0)
    for value in moments.values():
        assert int(value["step"])==step
        assert all(value[key].isfinite().all() for key in ("exp_avg","exp_avg_sq"))


def index_grid(root, directory, category, rows, frozen):
    config=frozen["config"]
    index,curves,status=[],{},[]
    for spec in rows:
        run=directory/spec["run_id"]
        outcome=current_status(run)
        assert outcome in ("trained","failed"),(category,spec["run_id"],outcome)
        status.append({"cohort":category,**spec,"state":outcome})
        record=read_json(run/"trained.json") if outcome=="trained" else None
        if record:
            curve=curve_rows(run/record["curve"])
            assert [r["step"] for r in curve]==schedule(spec,config)
            assert all("test" not in r and r["step"]==r["optimizer_updates"]
                       and r["examples"]==r["step"]*config["batch_size"] for r in curve)
            assert curve[-1]==record["terminal"]
            assert min(curve,key=lambda row:row["validation"]["loss"])==record["best"]
            assert all(checkpoint_path(run/record["attempt"],step).is_file()
                       for step in checkpoints(spec,config)|{record["best"]["step"]})
            curves[spec["run_id"]]=curve
        for path in sorted(run.glob("attempt-*/checkpoints/*.pt")):
            saved=packet(path)
            step=int(path.stem)
            assert saved["format"]==FORMAT and saved["freeze_id"]==frozen["freeze_id"]
            assert saved["next_batch"]==step and saved["metrics"]["step"]==step
            assert saved["spec"]["run_id"]==spec["run_id"]
            assert saved["split_hash"]==frozen["data"]["partitions"]["train"]["hashes"]["pairs"]
            assert saved["batch_hash"]==frozen["batch_hashes"][str(spec["seed"])][str(saved["spec"]["steps"])]
            assert sum(p.numel() for p in saved["model"].values())==spec["parameter_count"]
            assert (path.parents[1]/saved["best_path"]).is_file()
            assert saved["best_step"] <= step
            verify_moments(saved,step,config)
            roles=[]
            if step==0:
                roles.append("initialization")
            if step in checkpoints(spec,config):
                roles.append("milestone")
            if record and record["attempt"]==path.parents[1].name:
                if step==spec["steps"]:
                    roles.append("terminal")
                if step==record["best"]["step"]:
                    roles.append("best-validation")
            relative=str(path.relative_to(root))
            index.append({"cohort":category,**{key:spec[key] for key in ("run_id","task","group","d","seed","width")},
                          "step":step,"attempt":path.parents[1].name,
                          "attempt_status":read_json(path.parents[1]/"status.json")["state"],
                          "roles":";".join(roles or ["archived"]),
                          "weights_path":relative,"optimizer_path":relative,"rng_path":relative,
                          "bytes":path.stat().st_size,"sha256":file_hash(path),"resume_available":True})
    return index,curves,status


def flatten(runs):
    rows=[]
    for run in runs:
        row={key:run[key] for key in ("run_id","task","group","d","seed","width","parameter_count",
                                      "estimated_inference_flops","estimated_step_flops","end_to_end_seconds")}
        for endpoint in ("terminal","best"):
            point=run[endpoint]
            row[f"{endpoint}_step"]=point["step"]
            for field in ("training_seconds","evaluation_seconds","gpu_allocated_peak_bytes",
                          "gpu_reserved_peak_bytes","estimated_flops"):
                row[f"{endpoint}_{field}"]=point.get(field)
            for split,data in (("train",point["train"]),("validation",point["validation"]),
                               ("test",run["test"][endpoint])):
                for field in ("loss","accuracy","margin_mean","reversal_joint_accuracy",
                              "reversal_both_orientations_correct"):
                    row[f"{endpoint}_{split}_{field}"]=data.get(field)
                for j in range(3):
                    for field in ("component_accuracy","component_loss","component_margin"):
                        row[f"{endpoint}_{split}_{field}_{j}"]=data[field][j]
        rows.append(row)
    return rows


def contrasts(rows, config):
    lookup={(r["task"],r["group"],r["seed"]):r for r in rows}
    pairs, estimates=[],[]
    for task in config["tasks"]:
        for candidate,control in BASELINES.items():
            values=[]
            for seed in config["seeds"]:
                a,b=(lookup.get((task,group,seed)) for group in (control,candidate))
                gain=None if a is None or b is None else a["terminal_test_loss"]-b["terminal_test_loss"]
                pairs.append({"task":task,"baseline":control,"candidate":candidate,"seed":seed,"gain":gain,
                              "baseline_loss":a["terminal_test_loss"] if a else None,
                              "candidate_loss":b["terminal_test_loss"] if b else None,
                              "status":"paired" if gain is not None else "missing"})
                if gain is not None:
                    values.append(gain)
            l0,h0=interval(values)
            low,high=interval(values,config["family_size"])
            threshold=config["practical_gain"]
            status=("insufficient" if low is None else "harm" if high<0 else
                    "practical gain" if low>threshold else "practical gain excluded" if high<threshold else "inconclusive")
            estimates.append({"task":task,"baseline":control,"candidate":candidate,"paired":len(values),
                              "planned":len(config["seeds"]),"gain":mean(values) if values else None,
                              "pointwise_low":l0,"pointwise_high":h0,"simultaneous_low":low,"simultaneous_high":high,
                              "classification":status})
    assert len(estimates)==config["family_size"]
    return estimates,pairs


def mechanism_rows(curves,specs,cohort):
    out=[]
    for spec in specs:
        for step in curves.get(spec["run_id"],[]):
            if "mechanism" not in step:
                continue
            info=step["mechanism"]
            for split in ("train","validation"):
                row={"cohort":cohort,**{key:spec[key] for key in ("run_id","task","group","seed","width")},
                     "step":step["step"],"split":split,
                     "jacobian_largest_singular_median":info[split]["jacobian"]["median"][0]}
                for j,part in enumerate(info[split]["terms"]):
                    for key,number in part.items():
                        row[f"stage_{j}_{key}"]=number
                for j,term in enumerate(info[split]["embedding_gradients"]):
                    for basis,value in term.items():
                        row[f"table_{j}_{basis}_gradient_max_norm"]=value["max_norm"]
                for j,values in enumerate(info["embedding_update"]):
                    for key,value in values.items():
                        row[f"table_{j}_{key}"]=value
                out.append(row)
    return out


def diagnostic_rows(curves, rows, cohort, primary_steps):
    output=[]
    for spec in rows:
        points=curves.get(spec["run_id"],[])
        for row in points:
            if row["step"] in (primary_steps,spec["steps"]):
                output.append({"cohort":cohort,**{k:spec[k] for k in ("run_id","task","group","width","seed")},
                               "step":row["step"],"train_loss":row["train"]["loss"],"train_joint_accuracy":row["train"]["accuracy"],
                               "validation_loss":row["validation"]["loss"],"validation_joint_accuracy":row["validation"]["accuracy"]})
    return output


def figures(out, config, rows, curve, estimates, mechanics, capacity=()):
    order=config["groups"]
    def save(pdf,fig):
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,"font.size":9})
    with PdfPages(out/"endpoints_and_resources.pdf") as pdf:
        for fields in (("terminal_test_loss","best_test_loss"),("terminal_test_accuracy","best_test_accuracy"),
                       ("terminal_training_seconds","terminal_evaluation_seconds"),
                       ("parameter_count","terminal_gpu_allocated_peak_bytes")):
            fig,axes=plt.subplots(2,2,figsize=(10,6))
            for i,task in enumerate(config["tasks"]):
                for j,field in enumerate(fields):
                    ax=axes[j,i]
                    scale=2**20 if field.endswith("bytes") else 1
                    for k,g in enumerate(order):
                        values=[r[field]/scale for r in rows if r["task"]==task and r["group"]==g and r[field] is not None]
                        ax.scatter(np.linspace(k-.14,k+.14,len(values)),values,color=COLORS[g],s=10,alpha=.65)
                        if values:
                            ax.scatter(k,mean(values),color=COLORS[g],s=120,marker="_")
                    label=field.replace("_"," ").replace("peak bytes","peak (MiB)")
                    ax.set(title=task if j==0 else "",ylabel=label)
                    ax.set_xticks(range(len(order)),order)
            save(pdf,fig)
    with PdfPages(out/"paired_contrasts.pdf") as pdf:
        fig,axes=plt.subplots(1,2,figsize=(9,4))
        for ax,task in zip(axes,config["tasks"],strict=True):
            for i,r in enumerate(s for s in estimates if s["task"]==task):
                if r["simultaneous_low"] is None:
                    continue
                ax.plot([r["simultaneous_low"],r["simultaneous_high"]],[i,i],color="#8b99a7",lw=2,
                        label="Simultaneous 95%" if i==0 else None)
                ax.plot([r["pointwise_low"],r["pointwise_high"]],[i,i],color="#245d90",lw=2.4,
                        label="Pointwise 95%" if i==0 else None)
                ax.plot(r["gain"],i,"o",color="#245d90",ms=4)
            ax.axvline(0,color="#333",lw=.7)
            ax.axvline(config["practical_gain"],color="#a35830",ls="--",lw=.8)
            ax.set(yticks=range(3),yticklabels=[f"{g} vs {base}" for g,base in BASELINES.items()],
                   title=task,xlabel="Reduction in mean test cross-entropy (nats)")
            ax.legend(frameon=False,fontsize=7)
        save(pdf,fig)
    with PdfPages(out/"learning_and_mechanism.pdf") as pdf:
        for compute,metric in ((False,"loss"),(True,"loss"),(False,"accuracy")):
            fig,axes=plt.subplots(2,2,figsize=(10,6))
            for i,task in enumerate(config["tasks"]):
                for j,split in enumerate(("train","validation")):
                    axis=axes[j,i]
                    for g in order:
                        series=[curve[r["run_id"]] for r in rows if r["task"]==task and r["group"]==g]
                        if series:
                            x=[r["estimated_flops"]/1e9 if compute else r["step"] for r in series[0]]
                            m=np.asarray([[r[split][metric] for r in seq] for seq in series])
                            axis.plot(x,m.mean(axis=0),label=g,color=COLORS[g],lw=1)
                            axis.fill_between(x,*np.quantile(m,[.25,.75],axis=0),color=COLORS[g],alpha=.1)
                    axis.set(xlabel="Estimated train GFLOPs" if compute else "Optimizer updates",
                             ylabel=f"{split.title()} loss (nats)" if metric=="loss" else f"{split.title()} joint accuracy",
                             title=task if j==0 else "")
                    axis.legend(frameon=False,ncol=2,fontsize=7)
            save(pdf,fig)
        fields=("stage_0_bilinear_central_rms","stage_3_bilinear_central_rms",
                "jacobian_largest_singular_median","table_0_algebra_gradient_max_norm",
                "table_0_coordinates_gradient_max_norm","table_0_central_coordinate_rms")
        for field in fields:
            fig,axes=plt.subplots(1,2,figsize=(10,3.8))
            for axis,task in zip(axes,config["tasks"],strict=True):
                for g in order:
                    values=defaultdict(list)
                    for r in mechanics:
                        if (r["cohort"],r["task"],r["group"],r["split"])==("main",task,g,"validation"):
                            values[r["step"]].append(r[field])
                    if values:
                        axis.plot(sorted(values),[mean(values[k]) for k in sorted(values)],color=COLORS[g],label=g)
                axis.set(title=task,xlabel="Optimizer updates",ylabel=field.replace("_"," "))
                axis.legend(frameon=False,ncol=2,fontsize=7)
            save(pdf,fig)
    if capacity:
        with PdfPages(out/"capacity_and_horizon.pdf") as pdf:
            fig,axes=plt.subplots(1,2,figsize=(9,4))
            for ax,task in zip(axes,config["tasks"],strict=True):
                for group in ("R3","H3"):
                    for width in (config["width"],config["diagnostic"]["width"]):
                        matching=[r for r in capacity if (r["task"],r["group"],r["width"])==(task,group,width)]
                        for j,seed in enumerate(sorted({r["seed"] for r in matching})):
                            seq=sorted((r for r in matching if r["seed"]==seed),key=lambda r:r["step"])
                            ax.plot([r["step"] for r in seq],[r["validation_joint_accuracy"] for r in seq],
                                    marker=".",color=COLORS[group],alpha=.65,ls="-" if width==128 else "--",
                                    label=f"{group}, width {width}" if j==0 else None)
                ax.set(title=task,xlabel="Optimizer updates",ylabel="Validation joint accuracy")
                if ax.lines:
                    ax.legend(frameon=False,fontsize=7)
            save(pdf,fig)


def percentage(number):
    return f"{100*number:.2f}%"


def mean_field(rows, field):
    return mean(r[field] for r in rows)


def reports(out, frozen, audit, rows, estimates, gate, capacity, intervention, alignment, concentration=()):
    config=frozen["config"]
    methods=(
        f"The study used {config['steps']:,} FP32 Adam updates, batch size {config['batch_size']}, and "
        f"{len(config['seeds'])} paired fresh seeds on a single seeded split. Both operand roles had "
        "independent categorical embeddings. All models used three residual blocks, width 128, "
        "and three categorical heads. The loss was the mean of the three coordinate losses. "
        "Nonabelian models used the first-kind Heisenberg product in fusion and residuals and "
        "left-trivialized Adam on the two tables. The Euclidean models reduced to dense ordinary Adam."
    )
    counts=(
        f"{audit['main_trained']} of {audit['main_planned']} main runs reached the terminal endpoint. "
        f"{audit['main_failed']} main runs recorded failures. The archive index contains "
        f"{audit['checkpoint_count']:,} model and optimizer packets."
    )
    table=["| Task | Candidate | Control | Pairs | Gain | Pointwise 95% | Simultaneous 95% | Outcome |",
           "|---|---|---|---:|---:|---:|---:|---|"]
    nats=lambda x:f"{x:.4f}" if x is not None else "—"
    for r in estimates:
        table.append(f"| {r['task']} | {r['candidate']} | {r['baseline']} | {r['paired']}/{r['planned']} | "
                     f"{nats(r['gain'])} | [{nats(r['pointwise_low'])}, {nats(r['pointwise_high'])}] | "
                     f"[{nats(r['simultaneous_low'])}, {nats(r['simultaneous_high'])}] | {r['classification']} |")
    supported=[r for r in estimates if r["classification"]=="practical gain"]
    harms=[r for r in estimates if r["classification"]=="harm"]
    exclusions=sum(r["classification"]=="practical gain excluded" for r in estimates)
    inconclusive=sum(r["classification"] in ("insufficient","inconclusive") for r in estimates)
    outcomes=(
        f"{len(supported)} of six contrasts cleared the 0.05-nat practical threshold with the simultaneous "
        f"intervals. {len(harms)} intervals supported harm. {exclusions} additional contrasts excluded a gain "
        f"of 0.05 nats, and {inconclusive} remained inconclusive."
    )
    if supported:
        targets=", ".join(f"{r['candidate']} on {r['task']}" for r in supported)
        outcomes+=f" The supported comparisons were {targets}."
        if {r["task"] for r in supported}=={"B-nc"}:
            outcomes+=" The observed benefit was confined to the task aligned with the Heisenberg product."
    descriptive=[]
    for task in config["tasks"]:
        matches=[r for r in estimates if r["task"]==task and r["baseline"]=="R5" and r["gain"] is not None]
        baseline_rows=[r for r in rows if (r["task"],r["group"])==(task,"R5")]
        if not matches or not baseline_rows:
            continue
        baseline_accuracy=percentage(mean_field(baseline_rows,"terminal_test_accuracy"))
        if task=="B-add":
            descriptive.append(f"On B-add at d=5, R5 reached {baseline_accuracy} mean joint accuracy. "
                               "The additive baseline was near saturation.")
            continue
        info=[]
        for match in matches:
            selection=[r for r in rows if (r["task"],r["group"])==(task,match["candidate"])]
            accuracy=percentage(mean_field(selection,"terminal_test_accuracy"))
            info.append(f"{accuracy} for {match['candidate']}")
        descriptive.append(f"On B-nc at d=5, mean joint accuracy was {baseline_accuracy} for R5 and "
                           f"{' and '.join(info)}. These accuracy differences are descriptive.")
    endpoint=["| Task | Group | Seeds | Parameters | Terminal test loss | Terminal joint | "
              "Selected test loss | Selected joint | Terminal train joint | B-nc reversal joint |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    resources=["| Task | Group | Train GFLOPs | Training seconds | Evaluation seconds | Inference ms per 256 (pilot) |",
               "|---|---|---:|---:|---:|---:|"]
    profiled={(row["task"],row["group"]):row["inference_seconds_per_256_validation_pairs"]*1000
              for row in frozen["pilot"]["runs"] if row["width"]==config["width"]
              and "inference_seconds_per_256_validation_pairs" in row}
    for task in config["tasks"]:
        for g in config["groups"]:
            subset=[r for r in rows if r["task"]==task and r["group"]==g]
            if not subset:
                endpoint.append(f"| {task} | {g} | 0/{len(config['seeds'])} | — | — | — | — | — | — | — |")
                continue
            first=subset[0]
            turn=percentage(mean_field(subset,"terminal_test_reversal_joint_accuracy")) if task=="B-nc" else "—"
            endpoint.append(f"| {task} | {g} | {len(subset)}/{len(config['seeds'])} | {first['parameter_count']:,} | "
                            f"{mean_field(subset,'terminal_test_loss'):.4f} | {percentage(mean_field(subset,'terminal_test_accuracy'))} | "
                            f"{mean_field(subset,'best_test_loss'):.4f} | {percentage(mean_field(subset,'best_test_accuracy'))} | "
                            f"{percentage(mean_field(subset,'terminal_train_accuracy'))} | {turn} |")
            resources.append(f"| {task} | {g} | {first['terminal_estimated_flops']/1e9:.1f} | "
                             f"{mean_field(subset,'terminal_training_seconds'):.2f} | "
                             f"{mean_field(subset,'terminal_evaluation_seconds'):.2f} | {nats(profiled.get((task,g)))} |")
    split=frozen["data"]["partitions"]
    dataset=(
        f"The frozen partition contains {split['train']['size']:,} train, {split['validation']['size']:,} validation "
        f"and {split['test']['size']:,} test ordered pairs. Reversed pairs stay together. "
        "Vocabulary and component maps are frozen, with an exact known-coordinate oracle for each task. "
        "Uniform joint chance is 0.137% for B-add and 0.049% for B-nc. These are uniform-guess references."
    )
    uncovered=[]
    for task,offsets in frozen.get("class_offsets",{}).items():
        for part in ("validation","test"):
            values=split[part]["class_frequencies"][task]
            for j,classes in enumerate(values):
                absent=[str(k-offsets[j]) for k,count in enumerate(classes) if not count]
                if absent:
                    uncovered.append(f"{task} component {j+1} {part} omits {', '.join(absent)}.")
    if uncovered:
        dataset+=" "+" ".join(uncovered)
    diagnostics=["| Task | Width | Group | Seeds | 30k validation joint | 100k train joint | 100k validation joint |",
                 "|---|---:|---|---:|---:|---:|---:|"]
    gate_means=["| Task | Group | Mean training joint | Mean validation joint |",
                "|---|---|---:|---:|"]
    fit_context=[]
    cap_config=config["diagnostic"]
    for task,info in gate["gate"].items():
        for group,cell in info["means"].items():
            train=percentage(cell["train"]) if cell["train"] is not None else "—"
            validation=percentage(cell["validation"]) if cell["validation"] is not None else "—"
            gate_means.append(f"| {task} | {group} | {train} | {validation} |")
        if info["triggered"]:
            for width in (config["width"],config["diagnostic"]["width"]):
                for group in ("R3","H3"):
                    subset=[r for r in capacity if (r["task"],r["width"],r["group"])==(task,width,group)]
                    last=[r for r in subset if r["step"]==config["diagnostic"]["steps"]]
                    start=[r for r in subset if r["step"]==config["steps"]]
                    diagnostics.append(f"| {task} | {width} | {group} | {len(last)} | "
                                       f"{percentage(mean_field(start,'validation_joint_accuracy')) if start else '—'} | "
                                       f"{percentage(mean_field(last,'train_joint_accuracy')) if last else '—'} | "
                                       f"{percentage(mean_field(last,'validation_joint_accuracy')) if last else '—'} |")
            wide=[r for r in capacity if (r["task"],r["width"],r["step"]) ==
                  (task,cap_config["width"],cap_config["steps"])]
            euclidean=[r for r in wide if r["group"]=="R3"]
            if euclidean and mean_field(euclidean,"validation_joint_accuracy") < cap_config["euclidean_validation_accuracy_threshold"]:
                fit_context.append(f"The {task} width-512 Euclidean diagnostic remained below 50% mean joint "
                                   "validation accuracy at 100,000 updates. Results for this task should be read "
                                   "in the context of that weak baseline.")
            if wide and all(r["train_joint_accuracy"] < cap_config["train_accuracy_threshold"] for r in wide):
                fit_context.append(f"All {task} width-512 seeds remained below 80% joint training accuracy. "
                                   "The d=3 diagnostic remains uninformative about practical performance with "
                                   "adequately fitted models.")
    mechanisms=["| Task | Group | Mean loss increase when brackets are removed | Exact prediction agreement |",
                "|---|---|---:|---:|"]
    probes=["| Task | Group | Embedding affine RMSE | Constant probe RMSE | Fusion prototype joint | Final prototype joint |",
            "|---|---|---:|---:|---:|---:|"]
    for task in config["tasks"]:
        for group in config["groups"]:
            sub=[r for r in intervention if r["task"]==task and r["group"]==group
                 and r["endpoint"]=="terminal" and r["split"]=="test"]
            if sub:
                delta=mean(r["disabled_loss"]-r["intact_loss"] for r in sub)
                mechanisms.append(f"| {task} | {group} | {delta:.4f} | "
                                  f"{percentage(mean_field(sub,'exact_prediction_agreement'))} |")
            tokens=[r for r in alignment if (r["task"],r["group"],r["step"])==(task,group,config["steps"])]
            pairs=[r for r in concentration if (r["task"],r["group"],r["step"])==(task,group,config["steps"])]
            if tokens and pairs:
                probes.append(f"| {task} | {group} | {mean_field(tokens,'affine_rmse'):.3f} | "
                              f"{mean_field(tokens,'constant_rmse'):.3f} | "
                              f"{percentage(mean_field(pairs,'validation_joint_accuracy'))} | "
                              f"{percentage(mean_field(pairs,'post_processor_validation_joint_accuracy'))} |")
    root=out.parent
    capacities="\n".join(diagnostics) if len(diagnostics)>2 else "The validation gate did not trigger."
    table="\n".join(table)
    report=f"""# Phase II Branch B results

{counts} {outcomes}

## Design

{methods}

{dataset}

## Terminal test comparisons

A positive gain is the matched Euclidean loss minus the candidate loss. Two-sided
paired Student intervals use a family of six and a practical threshold of
{config['practical_gain']} nats per component. The estimand averages completed
seed pairs on this split. The sample is small and uncertainty is conditional on
the shared split.

{table}

{chr(10).join(endpoint)}

{" ".join(descriptive)}

The per-run tables include all component accuracies, joint and component margins,
reversal-sensitive outcomes and the earliest minimum-validation-loss endpoint.
The reversal column uses ordered pairs whose target changes when operands are
swapped.

## Validation-only capacity and horizon check

The task-level gate used 80% mean joint training accuracy and 50% Euclidean
mean joint validation accuracy at width 128. The spec fixes both groups, the
first four seeds, and the 100,000-step horizon. The width-512 checkpoints at
30,000 and 100,000 compare capacity and horizon. The width-128 models continued
from the original 30,000-step optimizer state.

{chr(10).join(gate_means) if len(gate_means)>2 else ""}

{capacities}

{" ".join(fit_context)}

Skipped continuations due to unavailable primary checkpoints total {len(gate['skipped_continuations'])}.
The diagnostic cohorts contributed {audit['diagnostic_failed']} recorded failures.
The durable diagnostic plan records all gate values and resolved arms.

## Mechanistic diagnostics

The archive includes activation and embedding coordinates, fusion and residual
bracket terms, Jacobian singular values, coordinate and left-basis gradients,
Adam moment norms and embedding-update displacements at scheduled milestones.
The {len(alignment):,} embedding alignments used training-only probe tokens for
fitting and disjoint vocabulary IDs for evaluation. The model's training pairs
can contain any vocabulary ID. The class-centroid probes used only training
pairs for fitting. Distances use Euclidean storage coordinates, and the token
targets are the original vocabulary triples. Alignment and separation leave
the implemented algorithm underdetermined.

{chr(10).join(probes) if len(probes)>2 else ""}

The fixed-weight intervention turned off bracket terms in fusion and all
residuals. The weights, width and decoder were held fixed. This tests the
trained model's dependence on the bracket terms. It leaves the causal effect of
using an intrinsic optimizer during training unresolved.

{chr(10).join(mechanisms)}

## Compute and limits

{chr(10).join(resources)}

Resource figures include a nominal operation proxy and measured shared-device
timing. The inference pilot timed 100 forwards after 20 warm-ups on batches of
256 validation pairs. The main exposure control was equal steps and batch
size. The nonabelian architecture and the embedding optimizer change together.
Loss gains on weak joint fit have limited practical value.

## Artifacts and reproduction

The frozen [manifest](results/phase2/b/manifest.json) records the split,
vocabulary, settings, source hashes, paired minibatch fingerprints, actual
commands, Adam basis and hardware. Durable outputs are at `{root}` on willbanks.
Weights and moments are in `runs/` and `diagnostic/`. The portable index is
`analysis/checkpoint-index.csv` with paths relative to the archive root,
packet roles, SHA-256 hashes, byte sizes and resume availability. Raw curves
reside next to the packets. The plots are `analysis/endpoints_and_resources.pdf`,
`analysis/paired_contrasts.pdf`, `analysis/learning_and_mechanism.pdf` and
`analysis/capacity_and_horizon.pdf` when the validation gate triggers.
The [implementation record](notes/phase2/b/IMPLEMENTATION.md) gives launch,
resume and export commands.
"""
    (out/"REPORT-PHASE2-B.md").write_text(report)
    (out/"SCIENTIFIC-NOTE.md").write_text(f"""# Phase II Branch B scientific note

{counts}

{outcomes}

{table}

{" ".join(descriptive)}

The two tasks use the same token vocabulary and ordered-pair partitions. B-add
uses coordinate addition. B-nc uses the noncommutative rank-one Heisenberg
law in rescaled coordinates. All groups are contractible and are compared
with an additive group of the same dimension. Exact joint accuracies and the
bounded capacity diagnostic contextualize the loss comparisons.

{capacities}

The study tests one architecture, optimizer, budget and split. The
[full report](../../../REPORT-PHASE2-B.md) includes absolute fit, prediction
reversals, ablations and resource measurements.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--repository",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    root=args.root
    frozen=read_json(root/"manifest.json")
    evaluation=read_json(root/"evaluation.json")
    gate=read_json(root/"diagnostic-plan.json")
    assert {evaluation["freeze_id"],gate["freeze_id"]}=={frozen["freeze_id"]}
    main_plan=read_json(root/"plan.json")
    assert len(evaluation["runs"])+len(evaluation["failures"])==len(main_plan)==120
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    index,curves,status=index_grid(root,root/"runs","main",main_plan,frozen)
    mechanics=mechanism_rows(curves,main_plan,"main")
    capacity=[]
    for name in ("wide","continued"):
        indexed, learning, states=index_grid(root,root/"diagnostic"/name,name,gate[name],frozen)
        index.extend(indexed)
        status.extend(states)
        capacity.extend(diagnostic_rows(learning,gate[name],name,frozen["config"]["steps"]))
        mechanics.extend(mechanism_rows(learning,gate[name],name))
    runs=evaluation["runs"]
    rows=flatten(runs)
    estimates,pairs=contrasts(rows,frozen["config"])
    figures(out,frozen["config"],rows,curves,estimates,mechanics,capacity)
    alignment,concentration,intervention=measure(root,frozen,runs)
    tables={"checkpoint-index":index,"status":status,"per_run":rows,"contrasts":estimates,
            "paired_seeds":pairs,"capacity":capacity,"mechanics":mechanics,
            "alignment":alignment,"class_separation":concentration,"bracket_intervention":intervention}
    for key,values in tables.items():
        write_csv(out/f"{key}.csv",values)
    audit={"main_trained":len(runs),"main_planned":len(main_plan),"main_failed":len(evaluation["failures"]),
           "diagnostic_trained":sum(r["state"]=="trained" and r["cohort"]!="main" for r in status),
           "diagnostic_failed":sum(r["state"]=="failed" and r["cohort"]!="main" for r in status),
           "checkpoint_count":len(index),"paired_rows":len(pairs),
           "completed_pairs":sum(r["status"]=="paired" for r in pairs)}
    write_json(out/"audit.json",audit)
    reports(out,frozen,audit,rows,estimates,gate,capacity,intervention,alignment,concentration)
    if args.repository:
        export=args.repository/"results/phase2/b"
        for name in ("audit.json","per_run.csv","contrasts.csv","paired_seeds.csv","capacity.csv",
                     "status.csv","bracket_intervention.csv"):
            if (out/name).is_file():
                copy_atomically(out/name,export/name)
        for name in ("manifest.json","plan.json","diagnostic-plan.json","commands.jsonl"):
            if (root/name).is_file():
                copy_atomically(root/name,export/name)
        copy_atomically(out/"REPORT-PHASE2-B.md",args.repository/"REPORT-PHASE2-B.md")
        copy_atomically(out/"SCIENTIFIC-NOTE.md",args.repository/"notes/phase2/b/SCIENTIFIC-NOTE.md")
    print(f"Audited {audit['checkpoint_count']} packets and reported {len(rows)} primary endpoints.",flush=True)


if __name__=="__main__":
    main()
