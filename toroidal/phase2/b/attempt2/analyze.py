"""Panels, checkpointed trajectories, frozen interventions and study report."""

import argparse
from collections import defaultdict
import csv
import errno
import hashlib
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from toroidal.attempt2.analyze import write_csv
from toroidal.attempt2.report import copy_atomically
from toroidal.phase2.b.runner import curve_rows
from .interpret import run_probes
from .protocol import read_json, write_json
from .stats import attainment, comparisons, summarize


COLORS = {"B00":"#373b45","B10":"#23658e","B01":"#a15e38","B11":"#257361"}
ENDPOINT = ("terminal","best")
SUBGROUP = ("reversal_sensitive_central_accuracy","reversal_joint_accuracy","reversal_both_orientations_correct",
            "prediction_reversal_joint_consistency","prediction_reversal_central_consistency")


def flat_runs(runs):
    output = []
    for run in runs:
        row = {key:run[key] for key in ("run_id","panel","seed","task","arm","F","O","parameter_count",
                                         "estimated_forward_flops","estimated_step_flops","estimated_bracket_training_flops",
                                         "estimated_intrinsic_adam_flops","temporary_increment_bytes","adam_moment_bytes",
                                         "end_to_end_seconds","batch_hash")}
        for stage in ENDPOINT:
            point=run[stage]
            for field in ("step","examples","estimated_flops","training_seconds","evaluation_seconds",
                          "gpu_allocated_peak_bytes","gpu_reserved_peak_bytes"):
                row[f"{stage}_{field}"]=point.get(field)
            for split,measures in (("train",point["train"]),("validation",point["validation"]),("test",run["test"][stage])):
                for metric in ("loss","accuracy","margin_mean",*SUBGROUP):
                    row[f"{stage}_{split}_{metric}"]=measures.get(metric)
                for j in range(3):
                    for metric in ("component_loss","component_accuracy","component_margin","component_logit_rms"):
                        row[f"{stage}_{split}_{metric}_{j}"]=measures[metric][j] if metric in measures else None
        row["terminal_train_examples_per_second"]=row["terminal_examples"]/row["terminal_training_seconds"]
        output.append(row)
    return output


def arm_summaries(rows, config):
    result = []
    for task in config["tasks"]:
        for arm in config["arms"]:
            subset = [r for r in rows if (r["task"],r["arm"])==(task,arm)]
            report = {"task":task,"arm":arm,"scheduled":config["panels"],"completed":len(subset)}
            for stage in ENDPOINT:
                for key in ("test_loss","test_accuracy","test_component_accuracy_0","test_component_accuracy_1",
                            "test_component_accuracy_2","train_accuracy","validation_accuracy",
                            *[f"test_{k}" for k in SUBGROUP]):
                    values = [r[f"{stage}_{key}"] for r in subset if r[f"{stage}_{key}"] is not None]
                    for label,fn in (("mean",mean),("median",median),("minimum",min),("maximum",max)):
                        report[f"{stage}_{key}_{label}"]=fn(values) if values else None
                for threshold in config["accuracy_thresholds"]:
                    successes=sum(r[f"{stage}_test_accuracy"]>=threshold for r in subset)
                    report[f"{stage}_test_n_ge_{threshold:g}"]=successes
                    report[f"{stage}_test_fraction_ge_{threshold:g}"]=successes/len(subset) if subset else None
            for key in ("parameter_count","terminal_training_seconds","terminal_evaluation_seconds",
                        "end_to_end_seconds","terminal_estimated_flops","terminal_train_examples_per_second",
                        "terminal_gpu_reserved_peak_bytes","temporary_increment_bytes","adam_moment_bytes"):
                values = [r[key] for r in subset if r[key] is not None]
                report[f"{key}_mean"] = mean(values) if values else None
            result.append(report)
    return result


def trajectory_data(root, runs, config):
    curves,censor = {},[]
    for run in runs:
        indexed = root/"runs"/run["run_id"]/run["curve"]
        curve = curve_rows(indexed)
        curves[run["run_id"]] = curve
        for record in attainment(curve,config):
            censor.append({**{k:run[k] for k in ("run_id","panel","task","arm")},**record})
    return curves,censor


def boot_complete(panel_rows, config):
    groups=defaultdict(list)
    for row in panel_rows:
        if row["complete_factorial"]:
            groups[row["panel"]].append(row)
    complete = [v for v in groups.values() if len(v)==len(config["tasks"])]
    vals = [next(r["full"] for r in panel if r["task"]=="B-nc") for panel in complete]
    return summarize(vals,1,config["practical_gain"])


def collect_resource(root):
    result={}
    gpu=root/"gpu-resource.csv"
    if gpu.is_file():
        with gpu.open() as f:
            rates=[]
            for row in csv.reader(f):
                if len(row)==5:
                    try:
                        rates.append([float(value.strip().split()[0]) for value in row[1:]])
                    except ValueError:
                        continue
        if rates:
            array=np.asarray(rates)
            result["gpu_samples"]=len(array)
            result["gpu_utilization_median"]=float(np.median(array[:,0]))
            result["gpu_utilization_p95"]=float(np.quantile(array[:,0],.95))
            result["gpu_peak_total_memory_used_mib"]=float(array[:,2].max())
    cpu=root/"cpu-resource.log"
    if cpu.is_file():
        usage=[]
        for line in cpu.read_text().splitlines():
            words=line.split()
            if len(words)>=17 and words[0].isdigit():
                usage.append(100-float(words[14]))
        if len(usage)>1:
            result["cpu_samples"]=len(usage)-1
            result["cpu_busy_median"]=float(np.median(usage[1:]))
    return result


def fig_setup(config, width=12, height=3.8):
    fig,axes = plt.subplots(1,len(config["tasks"]),figsize=(width,height),squeeze=False)
    return fig,axes[0]


def save(pdf,fig):
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def endpoint_figures(out, config, rows, panels, censor):
    arms = config["arms"]
    with PdfPages(out/"endpoints_and_attainment.pdf") as pdf:
        keys = ("terminal_test_loss","best_test_loss","terminal_test_accuracy","best_test_accuracy",
                "terminal_test_component_accuracy_0","terminal_test_component_accuracy_1","terminal_test_component_accuracy_2")
        for key in keys:
            fig,axes=fig_setup(config)
            for ax,task in zip(axes,config["tasks"],strict=True):
                for i,arm in enumerate(arms):
                    cell = [r[key] for r in rows if (r["task"],r["arm"])==(task,arm)]
                    ax.scatter(np.linspace(i-.13,i+.13,len(cell)),cell,color=COLORS[arm],alpha=.62,s=8)
                    if cell:
                        ax.scatter(i,mean(cell),s=120,marker="_",color=COLORS[arm])
                ax.set(title=task,xticks=range(len(arms)),xticklabels=arms,ylabel=key.replace("_"," "))
            save(pdf,fig)
        for metric in ("loss","joint"):
            fig,axes=fig_setup(config)
            for ax,task in zip(axes,config["tasks"],strict=True):
                for arm in arms[1:]:
                    data = [(p[f"{metric}_B00"],p[f"{metric}_{arm}"]) for p in panels if p["task"]==task
                            and p[f"{metric}_B00"] is not None and p[f"{metric}_{arm}"] is not None]
                    if data:
                        x,y = zip(*data,strict=True)
                        ax.scatter(x,y,label=arm,color=COLORS[arm],s=10,alpha=.65)
                xlo,xhi=ax.get_xlim()
                ylo,yhi=ax.get_ylim()
                lo,hi=min(xlo,ylo),max(xhi,yhi)
                ax.plot([lo,hi],[lo,hi],color="#777",lw=.65,ls="--")
                ax.set(title=task,xlabel=f"B00 terminal {metric}",ylabel=f"Candidate terminal {metric}")
                if ax.collections:
                    ax.legend(frameon=False,fontsize=7)
            save(pdf,fig)
        for length in (1,config["sustained_checks"]):
            fig,axes=fig_setup(config)
            for ax,task in zip(axes,config["tasks"],strict=True):
                for arm in arms:
                    for threshold in (.8,.9,.95):
                        subset=[r for r in censor if (r["task"],r["arm"],r["threshold"],r["consecutive"])==
                                (task,arm,threshold,length)]
                        if subset:
                            values=sorted(r["observed_step"] for r in subset if r["event"])
                            ax.step([0,*values,config["steps"]],[0,*((i+1)/len(subset) for i in range(len(values))),
                                    len(values)/len(subset)],where="post",color=COLORS[arm],
                                    ls={.8:":",.9:"--",.95:"-"}[threshold],lw=1,label=arm if threshold==.95 else None)
                ax.set(title=task,ylabel="Fraction attained",xlabel="Optimizer updates",ylim=(-.01,1.02))
                if ax.lines:
                    ax.legend(frameon=False,fontsize=7)
            fig.suptitle(f"Validation attainment in {length} logged evaluations · dotted 80%, dashed 90%, solid 95%")
            save(pdf,fig)


def contrast_figures(out, config, estimates, panels):
    with PdfPages(out/"paired_and_factorial.pdf") as pdf:
        for families in (("primary","secondary"),("exploratory",)):
            fig,axes=fig_setup(config)
            for ax,task in zip(axes,config["tasks"],strict=True):
                series=[r for r in estimates if r["task"]==task and r["family"] in families]
                for i,r in enumerate(series):
                    if r["low"] is not None:
                        ax.plot([r["low"],r["high"]],[i,i],color="#9da5ab",lw=2)
                        ax.plot([r["point_low"],r["point_high"]],[i,i],color="#26648b",lw=1.3)
                        ax.plot(r["gain"],i,"o",ms=4,color="#26648b")
                ax.axvline(0,color="#555",lw=.7)
                ax.axvline(config["practical_gain"],color="#a15e38",lw=.75,ls="--")
                ax.set(title=task,xlabel="Paired loss difference (nats)",yticks=range(len(series)),
                       yticklabels=[r["effect"] for r in series])
            fig.suptitle("Primary and 11-contrast family · blue pointwise" if "primary" in families
                         else "Exploratory simple effects · pointwise 95% intervals")
            save(pdf,fig)
        fig,axes=fig_setup(config)
        for ax,task in zip(axes,config["tasks"],strict=True):
            for p in panels:
                if p["task"]==task:
                    for i,arm in enumerate(config["arms"][1:]):
                        if p["loss_B00"] is not None and p[f"loss_{arm}"] is not None:
                            ax.scatter(i+(p["panel"]%11-5)*.02,p["loss_B00"]-p[f"loss_{arm}"],
                                       color=COLORS[arm],s=9,alpha=.52)
            ax.axhline(0,color="#444",lw=.7)
            ax.axhline(config["practical_gain"],color="#a15e38",lw=.65,ls="--")
            ax.set(title=task,ylabel="Panel gain versus B00 (nats)",xticks=range(3),xticklabels=config["arms"][1:])
        save(pdf,fig)


def curve_figures(out, config, rows, curves, pilot):
    with PdfPages(out/"learning_and_resources.pdf") as pdf:
        for field,scale,label in (("step",1,"Updates"),("examples",1e6,"Examples (millions)"),
                                  ("estimated_flops",1e9,"Estimated GFLOPs"),("training_seconds",1,"Training-only seconds")):
            for key in ("loss","accuracy"):
                fig,axarr=plt.subplots(2,3,figsize=(12,6),squeeze=False)
                for i,task in enumerate(config["tasks"]):
                    all_runs=[curves[r["run_id"]] for r in rows if r["task"]==task]
                    if not all_runs:
                        continue
                    right=min(c[-1][field] for c in all_runs)
                    left=max(c[0][field] for c in all_runs)
                    timeline=np.linspace(left,right,151)
                    for j,split in enumerate(("train","validation")):
                        ax=axarr[j,i]
                        for arm in config["arms"]:
                            series=[curves[r["run_id"]] for r in rows if (r["task"],r["arm"])==(task,arm)]
                            if series:
                                values=np.asarray([np.interp(timeline,[p[field] for p in curve],[p[split][key] for p in curve])
                                                   for curve in series])
                                ax.plot(timeline/scale,values.mean(axis=0),lw=1,color=COLORS[arm],label=arm)
                                ax.fill_between(timeline/scale,*np.quantile(values,[.25,.75],axis=0),color=COLORS[arm],alpha=.12)
                        ax.set(title=task if j==0 else "",xlabel=label,ylabel=f"{split.title()} {key}")
                        if ax.lines:
                            ax.legend(frameon=False,fontsize=7)
                save(pdf,fig)
        for key in ("terminal_training_seconds","terminal_evaluation_seconds","end_to_end_seconds",
                    "terminal_train_examples_per_second","terminal_gpu_reserved_peak_bytes","parameter_count"):
            fig,axes=fig_setup(config)
            for ax,task in zip(axes,config["tasks"],strict=True):
                for i,arm in enumerate(config["arms"]):
                    vals=[r[key] for r in rows if (r["task"],r["arm"])==(task,arm) and r[key] is not None]
                    scale=2**20 if key.endswith("bytes") else 1
                    ax.scatter(np.linspace(i-.12,i+.12,len(vals)),np.asarray(vals)/scale,color=COLORS[arm],s=8,alpha=.6)
                ax.set(title=task,xticks=range(4),xticklabels=config["arms"],
                       ylabel=key.replace("_"," ").replace("bytes","(MiB)"))
            save(pdf,fig)
        fig,axes=fig_setup(config)
        for ax,task in zip(axes,config["tasks"],strict=True):
            for i,arm in enumerate(config["arms"]):
                profile=next((r for r in pilot["profiles"] if (r["task"],r["arm"])==(task,arm)
                              and "inference_seconds_per_256" in r),None)
                if profile:
                    ax.bar(i,1000*profile["inference_seconds_per_256"],color=COLORS[arm],width=.5)
            ax.set(title=task,xticks=range(4),xticklabels=config["arms"],ylabel="Pilot ms per 256 pairs")
        save(pdf,fig)


def mechanism_figures(out, config, mechanism, ablations):
    with PdfPages(out/"mechanisms_and_ablations.pdf") as pdf:
        for metric,label in (("loss_increase","Mean loss increase"),("joint_accuracy_drop","Mean joint accuracy decrease"),
                             ("prediction_agreement","Mean prediction agreement")):
            fig,axes=fig_setup(config)
            orders=("remove_fusion","remove_residuals","remove_all")
            for ax,task in zip(axes,config["tasks"],strict=True):
                for shift,arm in enumerate(config["arms"]):
                    vals = []
                    for name in orders:
                        filtered=[r[metric] for r in ablations if (r["task"],r["arm"],r["endpoint"],r["split"],r["intervention"])==
                                  (task,arm,"terminal","validation",name)]
                        vals.append(mean(filtered) if filtered else np.nan)
                    ax.bar(np.arange(3)+.18*(shift-1.5),vals,width=.17,color=COLORS[arm],label=arm)
                ax.set(title=task,ylabel=label,xticks=range(3),xticklabels=["Fusion","Residuals","All"])
                ax.legend(frameon=False,fontsize=7)
            save(pdf,fig)
        for field,label in (("stage_0_bracket_rms","Fusion bracket RMS"),
                            ("table_0_optimizer_bracket_rms","Left-table update bracket RMS"),
                            ("probe_joint_accuracy","Validation probe joint accuracy"),
                            ("central_accuracy","Validation probe central accuracy")):
            fig,axes=fig_setup(config)
            for ax,task in zip(axes,config["tasks"],strict=True):
                for arm in config["arms"]:
                    grouped=defaultdict(list)
                    subset=[r for r in mechanism if (r["task"],r["arm"],r["split"])==(task,arm,"validation")]
                    for row in subset:
                        grouped[row["panel"]].append(row)
                    for i,points in enumerate(grouped.values()):
                        points.sort(key=lambda r:r["step"])
                        values=[r["probe_component_accuracy"][2] if field=="central_accuracy" else r[field] for r in points]
                        ax.plot([r["step"] for r in points],values,color=COLORS[arm],lw=1.1 if points[0]["panel"]<=8 else .45,
                                alpha=.6 if points[0]["panel"]<=8 else .15,label=arm if i==0 else None)
                ax.set(title=task,ylabel=label,xlabel="Optimizer updates")
                if ax.lines:
                    ax.legend(frameon=False,fontsize=7)
            fig.suptitle("First eight panels emphasized · remaining panels retained")
            save(pdf,fig)
        fig,axes=fig_setup(config)
        for ax,task in zip(axes,config["tasks"],strict=True):
            for arm in config["arms"]:
                values=[r for r in mechanism if (r["task"],r["arm"],r["split"])==(task,arm,"validation")
                        and r["panel"]<=8]
                if values:
                    ax.scatter([r["table_0_optimizer_basis_update_norm"] for r in values],
                               [r["probe_component_accuracy"][2] for r in values],
                               color=COLORS[arm],label=arm,s=8,alpha=.55)
            ax.set(title=task,xlabel="Left-table Adam step norm in update basis",
                   ylabel="Validation probe central accuracy")
            if ax.collections:
                ax.legend(frameon=False,fontsize=7)
        fig.suptitle("Paired panels 1–8 at prespecified checkpoints")
        save(pdf,fig)


def show(x, scale=1, digits=4):
    return f"{x*scale:.{digits}f}" if x is not None else "—"


def interval_str(r, low="low", high="high"):
    return f"[{show(r[low])}, {show(r[high])}]"


def table_text(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |",
                      "| "+" | ".join("---" for _ in header)+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def counts_by_threshold(censor, config):
    out=[]
    for task in config["tasks"]:
        for arm in config["arms"]:
            for threshold in config["accuracy_thresholds"]:
                for k in (1,config["sustained_checks"]):
                    pieces=[r for r in censor if (r["task"],r["arm"],r["threshold"],r["consecutive"])==
                            (task,arm,threshold,k)]
                    success=sum(r["event"] for r in pieces)
                    out.append({"task":task,"arm":arm,"threshold":threshold,"consecutive":k,
                                "planned":config["panels"],"observed":len(pieces),"events":success,
                                "right_censored_at_horizon":len(pieces)-success,
                                "missing_or_failed":config["panels"]-len(pieces)})
    return out


def report(root,out,manifest,audit,estimates,arm_rows,thresholds,attrition,resources,mechanism,ablations):
    config=manifest["config"]
    main=next(r for r in estimates if r["family"]=="primary")
    exclusion=main["practical"]
    study_text=(
        f"The mean B-nc B11 gain over B00 was {show(main['gain'])} nats per component "
        f"across {main['n']} of {main['planned']} paired panels. The paired Student 95% interval was "
        f"{interval_str(main)} and the paired bootstrap sensitivity interval was "
        f"{interval_str(main,'bootstrap_low','bootstrap_high')}. "
        f"The zero-threshold result was **{main['direction']}**. "
        f"The 0.05-nat practical gain was **{exclusion}**."
    )
    endpoint=table_text(["Task","Arm","Pairs evaluated","Terminal loss","Terminal joint (%)","Selected loss",
                         "Selected joint (%)","Central accuracy (%)","Terminal train joint (%)"],
        [(r["task"],r["arm"],f"{r['completed']}/{r['scheduled']}",show(r["terminal_test_loss_mean"]),
          show(r["terminal_test_accuracy_mean"],100,2),show(r["best_test_loss_mean"]),
          show(r["best_test_accuracy_mean"],100,2),show(r["terminal_test_component_accuracy_2_mean"],100,2),
          show(r["terminal_train_accuracy_mean"],100,2)) for r in arm_rows])
    comparison=table_text(["Task","Effect","Family","Panels","Mean","SD","SE","Pointwise 95%",
                           "Family interval","Direction","0.05-nat gain"],
        [(r["task"],r["effect"],r["family"],r["n"],show(r["gain"]),show(r["sd"]),show(r["se"]),
          interval_str(r,"point_low","point_high"),interval_str(r),r["direction"],r["practical"]) for r in estimates])
    subgroup=table_text(["Task","Arm","B-nc reversal-sensitive joint (%)","Central (%)","Symmetric-task reversal consistency (%)"],
        [(r["task"],r["arm"],show(r["terminal_test_reversal_joint_accuracy_mean"],100,2),
          show(r["terminal_test_reversal_sensitive_central_accuracy_mean"],100,2),
          show(r["terminal_test_prediction_reversal_joint_consistency_mean"],100,2) if r["task"]!="B-nc" else "—")
         for r in arm_rows])
    threshold_view=table_text(["Task","Arm","First to 90%","Sustained 90%","Sustained right-censored","Missing"],
        [(task,arm,*[next(r[field] for r in thresholds if (r["task"],r["arm"],r["threshold"],r["consecutive"])==
                          (task,arm,.9,k)) for k,field in ((1,"events"),(3,"events"),(3,"right_censored_at_horizon"),
                                                         (3,"missing_or_failed"))])
         for task in config["tasks"] for arm in config["arms"]])
    profiles = {(r["task"],r["arm"]):r["inference_seconds_per_256"] for r in manifest["pilot"]["profiles"]
                if "inference_seconds_per_256" in r}
    work=table_text(["Task","Arm","Parameters","GFLOPs","Training s","Evaluation s","Examples/s","Inference ms per 256"],
        [(r["task"],r["arm"],show(r["parameter_count_mean"],digits=0),show(r["terminal_estimated_flops_mean"],1e-9,2),
          show(r["terminal_training_seconds_mean"],digits=2),show(r["terminal_evaluation_seconds_mean"],digits=2),
          show(r["terminal_train_examples_per_second_mean"],digits=1),show(profiles.get((r["task"],r["arm"])),1e3,3))
         for r in arm_rows])
    interventions=[]
    for task in config["tasks"]:
        for arm in config["arms"]:
            cell=[r for r in ablations if (r["task"],r["arm"],r["endpoint"],r["split"])==(task,arm,"terminal","validation")]
            means=[]
            for name in ("remove_fusion","remove_residuals","remove_all"):
                filtered=[r for r in cell if r["intervention"]==name]
                means.append(show(mean(r["loss_increase"] for r in filtered) if filtered else None, digits=3))
            interventions.append((task,arm,*means))
    ablation_table=table_text(["Task","Arm","Remove fusion","Remove residuals","Remove all"],interventions)
    train_counts=[p["splits"]["train"]["size"] for p in manifest["panels"]]
    rare = {task:{split:sum(any(count==0 for count in p["splits"][split]["class_counts"][task][2])
                           for p in manifest["panels"]) for split in ("validation","test")}
            for task in config["tasks"]}
    rare_table=table_text(["Task","Validation panels with missing central class","Test panels with missing central class"],
                         [(task,count["validation"],count["test"]) for task,count in rare.items()])
    timing=(
        f"The measured execution used {manifest['execution']['group_size']} independent streams on "
        f"{manifest['hardware'].get('accelerator',manifest['execution']['device'])}."
    )
    if "gpu_samples" in resources:
        timing+=f" Median sampled host GPU utilization was {show(resources['gpu_utilization_median'],digits=1)}%."
    if "cpu_samples" in resources:
        timing+=f" The host CPU was {show(resources['cpu_busy_median'],digits=1)}% busy at the median sample."
    conclusion=("The interval supports a practical gain for this B-nc configuration under the frozen protocol."
                if exclusion=="supported" else
                "The interval rules out the prespecified practical B-nc gain under the paired interval assumptions."
                if exclusion=="excluded" else
                "The replication leaves the practical gain uncertain. The effect estimate and its interval are the basis for this conclusion.")
    by_effect = {(r["task"],r["effect"]):r for r in estimates}
    by_arm = {(r["task"],r["arm"]):r for r in arm_rows}
    algebra,optimizer,interaction = (by_effect["B-nc",name] for name in ("algebra","optimizer","interaction"))
    sym,add = (by_effect[task,"full"] for task in ("B-sym","B-add"))
    reference,full,update_only = (by_arm["B-nc",arm] for arm in ("B00","B11","B01"))
    relative_time = (full["terminal_training_seconds_mean"]/reference["terminal_training_seconds_mean"]-1
                     if full["completed"] and reference["completed"] else None)
    effect_context = (
        "The original Branch B point estimate was +0.0589 nats per component on its single shared split. "
        f"The fresh-panel estimate was {show(main['gain'])}. This comparison of point estimates is descriptive. "
        f"The B-nc algebra and optimizer main effects were {show(algebra['gain'])} and {show(optimizer['gain'])}, "
        f"with simultaneous intervals {interval_str(algebra)} and {interval_str(optimizer)}. "
        f"The interaction estimate was {show(interaction['gain'])} with interval {interval_str(interaction)}."
    )
    accuracy_context = (
        f"The B-nc optimizer-only arm reached {show(update_only['terminal_test_accuracy_mean'],100,2)}% "
        f"mean joint accuracy, and the reference reached {show(reference['terminal_test_accuracy_mean'],100,2)}%. "
        "This accuracy comparison is descriptive. "
        f"The full B-sym gain was {show(sym['gain'])}, with simultaneous interval {interval_str(sym)}. "
        f"The full B-add interval was {interval_str(add)}, and its reference reached "
        f"{show(by_arm['B-add','B00']['terminal_test_accuracy_mean'],100,2)}% joint accuracy."
    )
    timing_context = (f"In B-nc, the full arm used {show(relative_time,100,1)}% "
                      "more mean training time at the fixed exposure."
                      if relative_time is not None and relative_time>0 else "")
    recommendation = (
        "A future study could test the supported instance in a new prespecified setting, subject to approval."
        if exclusion=="supported" else
        "Close this training sweep at its prespecified boundary. The archived paired trajectories provide "
        "a basis for examining seed-dependent failures and which prediction stages rely on the bracket."
    )
    note=f"""# Phase II Branch B Attempt 2

{audit['trained']} of {audit['scheduled']} main trajectories completed. The audit
recorded {audit['failed']} failures and indexed {audit['checkpoint_count']:,}
model and Adam packets.

{study_text}

{conclusion}

{effect_context}

{accuracy_context}

## Protocol

The independently seeded panel is the unit of inference. Each panel shared
one vocabulary, grouped split and minibatch order across all 12 cells. The
four arms received identical parameter initialization within a task and
panel. Training counts ranged from {min(train_counts):,}
to {max(train_counts):,} ordered pairs. Controls kept reversed pairs together
and covered all training classes and tokens. The tasks used additive,
alternating bilinear and symmetric bilinear targets. B-sym is isomorphic
to addition after a nonlinear central coordinate change.

The first flag controls fusion and residual multiplication. The second
flag controls the Adam basis and embedding update. All arms use the same
width, depth, initialization and real-weight optimizer. B10 and B01 are
the hybrid controls. The persistent coordinates and both Adam moment
vectors are in the indexed packets. O=1 additionally preserves the last
actual tangent direction for interpretability and zeros temporary increments
before every new Adam update.

{rare_table}

## Statistical results

{comparison}

The B-nc full comparison is the single primary endpoint. The 11 secondary
contrasts use simultaneous Bonferroni-adjusted paired Student intervals.
Simple effects use exploratory pointwise intervals. The interaction
threshold concerns direction and uncertainty. The 0.05-nat threshold applies
to performance gains. The bootstrap resampled whole paired panels
{config['bootstrap_resamples']:,} times using seed {config['bootstrap_seed']}.
The primary estimates use pairs with both arms available. The factorial
effects use panels with all four task arms. The all-12-cell complete-panel
sensitivity had {attrition['n']} panels, a mean primary gain of {show(attrition['gain'])}
and pointwise interval {interval_str(attrition)}. Missing and failed
members remain visible in the panel and status tables.

{endpoint}

{subgroup}

The published per-panel tables retain central and other component
accuracies, paired accuracy differences and the attained distributions
at 50%, 80%, 90%, 95% and 99%. Joint accuracy requires every head to be correct.
The study assesses generalization to new ordered combinations drawn from
the fixed vocabulary.

## Learning and resource costs

{threshold_view}

First attainment uses the earliest recorded qualifying evaluation. Sustained
attainment is confirmed on the third consecutive qualifying evaluation.
Unattained completed runs are right-censored at 30,000 updates.
Time and compute curves use the observed common support. A group shares
training-phase wall time. The estimated FLOP proxy charges bracket and
intrinsic Adam operations separately and omits memory traffic and kernel
launch overhead. Pilot inference timings include 20 warm-ups and 100
measured batches of 256.

{timing}

{timing_context}

{work}

## Mechanistic observations

The diagnostics recorded {len(mechanism):,} checkpoint/split rows in
coordinate space. Jacobian arrays use the first eight panels and the
validation-ranked best, lower median and worst panels separately per cell.
The 90/35 token probes use disjoint fit and assessment IDs within the
training vocabulary. Fits for bracket alignment and central-logit prediction
use only training probes. Validation measures fit error and correlation.
These are diagnostics of representations and do not identify an algorithm.

The table gives mean validation-probe loss increases on terminal checkpoints
when bracket operations are disabled in the indicated locations. The
shape-matched frozen intervention quantifies prediction dependence after
training. The factorial contrasts concern the effect of the training
configurations.

{ablation_table}

## Limits and archive

The primary effect averages over the specified fresh vocabulary, partition
and training seeds. It concerns these tasks, this architecture and this
training budget. The test set was generated for predictive scoring only
after the checkpoint and inventory audit. Both tested laws have a
contractible underlying manifold. A transfer result on B-sym would concern
a different synthetic bilinear target.

{recommendation}

The durable archive is `{root}` on willbanks. The portable index is
`analysis/checkpoint-index.csv`. The `analysis/` directory contains paired
effects, attainment, probes, interventions, figures and the archive manifest.
See the [implementation record](notes/phase2/b/attempt2/IMPLEMENTATION.md)
for reproduction and export commands.
"""
    (out/"REPORT-PHASE2-B-ATTEMPT2.md").write_text(note)
    (out/"SCIENTIFIC-NOTE.md").write_text(f"""# Phase II Branch B Attempt 2 scientific note

{study_text}

{conclusion}

{effect_context}

{accuracy_context}

{timing_context}

The panel design separates the contribution of forward noncommutative
operations from the basis and composition law used by Adam. Both factors
use the same parameter shapes and share initialization within each panel.

{comparison}

The test results concern new pairs of seen tokens across independently
seeded partitions. The four-arm comparisons and frozen prediction
interventions answer different questions about training and trained-model
dependence. The [full report](../../../../REPORT-PHASE2-B-ATTEMPT2.md)
includes joint and component performance, efficiency and archive details.

{recommendation}
""")


def publish(output,root,repository):
    dest=repository/"results/phase2/b/attempt2"
    notes=repository/"notes/phase2/b/attempt2"
    dest.mkdir(parents=True,exist_ok=True)
    notes.mkdir(parents=True,exist_ok=True)
    for key in ("per_run","paired_panels","contrasts","arm_summary","attainment_summary","status"):
        if (output/f"{key}.csv").is_file():
            copy_atomically(output/f"{key}.csv",dest/f"{key}.csv")
    for key in ("audit.json","resource_summary.json","archive-manifest.json","complete_panels_sensitivity.json"):
        copy_atomically(output/key,dest/key)
    for key in ("manifest.json","plan.json","commands.jsonl"):
        copy_atomically(root/key,dest/key)
    copy_atomically(output/"REPORT-PHASE2-B-ATTEMPT2.md",repository/"REPORT-PHASE2-B-ATTEMPT2.md")
    copy_atomically(output/"SCIENTIFIC-NOTE.md",notes/"SCIENTIFIC-NOTE.md")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--repository",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    torch.set_num_threads(1)
    root=args.root
    output=root/"analysis"
    manifest=read_json(root/"manifest.json")
    audit=read_json(output/"audit.json")
    evals=read_json(root/"evaluation.json")
    assert audit["freeze_id"]==evals["freeze_id"]==manifest["freeze_id"]
    assert audit["trained"]==len(evals["runs"]) and audit["failed"]==len(evals["failures"])
    assert audit["scheduled"]==audit["trained"]+audit["failed"]
    runs=evals["runs"]
    config=manifest["config"]
    rows=flat_runs(runs)
    effects,paired=comparisons(runs,manifest["panels"],config)
    summaries=arm_summaries(rows,config)
    curves,censor=trajectory_data(root,runs,config)
    thresholds=counts_by_threshold(censor,config)
    complete=boot_complete(paired,config)
    resources=collect_resource(root)
    alignment,mechanism,ablations,selection=run_probes(root,manifest,runs,output/"detailed",args.workers)
    tables={"per_run":rows,"paired_panels":paired,"contrasts":effects,"arm_summary":summaries,
            "attainment":censor,"attainment_summary":thresholds,"alignment":alignment,
            "mechanisms":mechanism,"bracket_interventions":ablations}
    for key,data in tables.items():
        write_csv(output/f"{key}.csv",data)
    write_json(output/"mechanism_selection.json",selection)
    write_json(output/"resource_summary.json",resources)
    write_json(output/"complete_panels_sensitivity.json",complete)
    archive={"freeze_id":manifest["freeze_id"],"model_format":"phase2b-attempt2-factorial-v1",
             "checkpoint_index":"analysis/checkpoint-index.csv","raw_curves":"runs/*/attempt-*/curve.jsonl.gz",
             "fit_data":"data/panel-*/{train,validation}.npz",
             "holdout":"regenerate from vocabulary/partition seeds and compare to manifest hashes",
             "training_config":"manifest.json","measured_evaluation":"evaluation.json",
             "verified_packets":audit["checkpoint_count"],"selection":"analysis/mechanism_selection.json",
             "analysis_tables":[f"analysis/{key}.csv" for key in tables]}
    archive["analysis_source_sha256"] = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                         for name in ("analyze.py","interpret.py")}
    write_json(output/"archive-manifest.json",archive)
    endpoint_figures(output,config,rows,paired,censor)
    contrast_figures(output,config,effects,paired)
    curve_figures(output,config,rows,curves,manifest["pilot"])
    mechanism_figures(output,config,mechanism,ablations)
    report(root,output,manifest,audit,effects,summaries,thresholds,complete,resources,mechanism,ablations)
    if args.repository:
        publication = {"repository":str(args.repository),"status":"published"}
        try:
            publish(output,root,args.repository)
        except OSError as error:
            if error.errno not in (errno.EDQUOT,errno.ENOSPC):
                raise
            publication.update(status="repository quota blocked export",error=str(error))
            print(f"Repository storage is full. Complete results remain in {output}",flush=True)
        write_json(output/"publication-status.json",publication)
    print(f"Published Attempt 2 outcomes for {len(runs)} trained runs and {audit['checkpoint_count']} indexed packets",flush=True)


if __name__=="__main__":
    main()
