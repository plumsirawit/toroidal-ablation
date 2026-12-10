"""Publish the complete audited Attempt 3 results and scientific note."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

from toroidal.attempt2.report import copy_atomically
from .protocol import read_json


def table(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def num(value, digits=3):
    return f"{float(value):.{digits}f}" if value not in ("",None) else "—"


def case_lines(contrasts):
    groups = Counter((r["baseline"],r["classification"]) for r in contrasts)
    rows=["| Baseline | Meaningful gain | Harm | Gain excluded above 0.05 | Inconclusive | Insufficient |",
          "|---|---:|---:|---:|---:|---:|"]
    for base in ("E00","F06"):
        rows.append(f"| {base} | {groups[base,'meaningful gain']} | {groups[base,'harm']} | "
                    f"{groups[base,'practical gain excluded']} | {groups[base,'inconclusive']} | {groups[base,'insufficient pairs']} |")
    return "\n".join(rows)


def outcome_lines(summary):
    rows=["| Task | Arm | Degrees | Seeds | Terminal loss | Terminal accuracy | Selected loss | Selected accuracy |",
          "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        info=r["fixed_degrees"] or "Euclidean"
        accuracy=[num(100*float(r[field]),1)+"%" if r[field] else "—"
                  for field in ("terminal_test_accuracy","best_test_accuracy")]
        rows.append(f"| {r['task']} | {r['arm']} | {info} | {r['n']} | {num(r['terminal_test_loss'])} | "
                    f"{accuracy[0]} | {num(r['best_test_loss'])} | {accuracy[1]} |")
    return "\n".join(rows)


def contrasts_text(contrasts):
    supported=[r for r in contrasts if r["classification"]=="meaningful gain"]
    harm=[r for r in contrasts if r["classification"]=="harm"]
    excluded=[r for r in contrasts if r["classification"]=="practical gain excluded"]
    lines=[]
    for base,title in (("E00","Euclidean baseline"),("F06","degree-one toroidal control")):
        chosen=[r for r in supported if r["baseline"]==base]
        if chosen:
            lines.append(f"Against the {title}, these comparisons cleared 0.05 nats under the simultaneous intervals.")
            lines.append("")
            lines.extend(f"- {r['task']}, {r['arm']}, gain {num(r['gain'])} nats, "
                         f"95% simultaneous interval [{num(r['simultaneous_low'])}, {num(r['simultaneous_high'])}], "
                         f"{r['n']}/{r['planned_pairs']} pairs." for r in chosen)
        else:
            lines.append(f"No comparison against the {title} established a practical gain.")
        lines.append("")
    if harm:
        lines.append("The following comparisons had simultaneous intervals entirely below zero.")
        lines.append("")
        lines.extend(f"- {'Ordinary' if r['task']=='integer' else 'Modular'} addition, {r['arm']} versus {r['baseline']}, "
                     f"gain {num(r['gain'])} nats [{num(r['simultaneous_low'])}, {num(r['simultaneous_high'])}]."
                     for r in harm)
        lines.append("")
    for r in excluded:
        task="ordinary" if r["task"]=="integer" else "modular"
        lines.append(f"For {task} addition, {r['arm']} versus {r['baseline']} had a simultaneous upper "
                     f"limit of {num(r['simultaneous_high'])} nats, below the 0.05-nat practical threshold.")
    if excluded:
        lines.append("")
    return "\n".join(lines), any(r["baseline"]=="E00" for r in supported)


def intervention_text(data):
    if data.get("status")!="complete":
        return f"The frozen-encoder intervention was skipped. {data.get('reason','The archive was unavailable.')}"
    source=data["archived_source"]["original_recomputed"]
    summary=[f"The original checkpoint reproduced modular validation loss {source['validation']['loss']:.3f} "
             f"and test loss {source['test']['loss']:.3f} nats.",
             "",
             "| Frozen-encoder intervention | Seeds | Decoder features | Trainable parameters | Terminal loss | Selected loss |",
             "|---|---:|---:|---:|---:|---:|"]
    arms=("degree_one","exact_degree_four","trainable_degree_four","harmonic_decoder_h1_to_h4")
    for arm in arms:
        rows=[r for r in data["results"] if r["arm"]==arm and not r["failed"]]
        if rows:
            summary.append(f"| {arm} | {len(rows)} | {rows[0]['decoder_features']} | {rows[0]['parameter_count']} | "
                           f"{mean(r['terminal_test']['loss'] for r in rows):.3f} | "
                           f"{mean(r['best_test']['loss'] for r in rows):.3f} |")
    summary.extend(["", "Each arm held the archived embedding tables fixed. These post-hoc results describe the "
                         "readout and processor changes on that representation under the probe schedule. "
                         "The probe outcomes leave the cause of the original training behavior open."])
    failed=[r for r in data["results"] if r["failed"]]
    if failed:
        summary.extend(["",f"{len(failed)} intervention runs recorded nonfinite gradients."])
    return "\n".join(summary)


def mechanism_text(out, per_run):
    spectra=table(out/"harmonic_spectrum_index.csv")
    diagnostic=table(out/"phase_and_classifier_diagnostics.csv")
    terminal_steps={r["run_id"]:r["terminal_step"] for r in per_run}
    end=[r for r in spectra if r["step"]==terminal_steps.get(r["run_id"]) and r["table"]=="A" and r["p_shared_max"]]
    p_count=sum(float(r["p_shared_max"])<=.05 for r in end)
    stochastic_end=[r for r in end if r["arm"]=="S00"]
    stochastic_hits=sum(float(r["p_shared_max"])<=.05 for r in stochastic_end)
    lookup={(r["run_id"],r["state_layer"]):r for r in diagnostic
            if r["step"]==terminal_steps.get(r["run_id"]) and r["task"]=="modular" and r["ideal_phase_validation_error_median"]}
    post=[float(r["ideal_phase_validation_error_median"]) for (_,layer),r in lookup.items() if layer=="3"]
    post_summary=f"The selected terminal modular probes had median angular errors from {min(post):.4f} to {max(post):.4f} turns." if post else ""
    lift_checks=[r["lift_error_within_tolerance"] for r in diagnostic
                 if r["state_layer"]=="3" and r["lift_error_within_tolerance"]]
    lift_summary=f"{lift_checks.count('True')} of {len(lift_checks)} dense circle probes met the FP64 lift-error tolerance of 1e-7."
    return (
        f"At the terminal checkpoint, {p_count-stochastic_hits} of {len(end)-len(stochastic_end)} modular fixed-circle models "
        f"and {stochastic_hits} of {len(stochastic_end)} modular S00 models had a shared-harmonic row-shuffle "
        "max-test p-value at most 0.05. This per-checkpoint calibration spans the 16 harmonics and "
        "96 nonzero frequencies, and the across-run count is exploratory. The indexed arrays retain both "
        f"embedding spectra, phase offsets and branch residuals. {post_summary}\n\n"
        "Scalar phase prototypes and ideal characters were fitted with training examples. Validation errors are "
        "evaluated as wrapped distances. The half-residue spacing applies to nearest ideal-phase decoding. "
        "Dense derivative maps use FP64 evaluation of the archived FP32 weights, with the ReLU derivative "
        f"away from kinks and PyTorch's selected subgradient at a kink. {lift_summary} "
        "Winding from ordered lookup samples depends on the interpolation. Branch assignments are stored "
        "at checkpoints. The gaps between checkpoints leave the timing and number of phase slips unidentified."
    )


def degree_text(root,out,per_run):
    stochastic=[r for r in per_run if r["arm"]=="S00"]
    patterns=Counter((r["task"],r["terminal_map_degrees"]) for r in stochastic)
    zero=0
    high=0
    terminal_entropies=[]
    model_templates={r["run_id"]:r for r in read_json(root/"evaluation.json")["runs"] if r["arm"]=="S00"}
    for row in stochastic:
        run=model_templates[row["run_id"]]
        zero+=any(value==0 for value in run["terminal"]["map_degrees"])
        high+=abs(run["terminal"]["map_product"])>4
        terminal_entropies.extend(run["terminal"]["selection"]["entropy"])
    rows=["| Task | Terminal MAP triple | Seeds |","|---|---|---:|"]
    rows.extend(f"| {task} | {triple} | {count} |" for (task,triple),count in sorted(patterns.items()))
    entropy=f"{min(terminal_entropies):.3g}–{max(terminal_entropies):.3g} nats" if terminal_entropies else "unavailable"
    timing=table(out/"degree_timing.csv")
    before_anneal=[r for r in timing if r["first_entropy_below_half_nat"]
                   and int(r["first_entropy_below_half_nat"]) < 25000]
    order=Counter(int(r["first_entropy_below_half_nat"]) <= int(r["first_shared_harmonic_step"])
                  for r in timing if r["first_shared_harmonic_step"] and r["first_entropy_below_half_nat"])
    timing_text=(f"In the logged trajectories, {len(before_anneal)} of {len(timing)} layers reached entropy below "
                 f"0.5 nats before the temperature reached zero at step 25,000. ")
    if order:
        timing_text+=(f"Among the {order.total()} modular layers with both signals, {order[True]} reached the "
                      "entropy threshold by the first significant shared-harmonic checkpoint. Harmonics were "
                      "measured at fewer checkpoints, so these timings are descriptive. ")
    return ("Each run deployed its current MAP triple for evaluation. The terminal distribution had "
            f"{zero} runs with at least one zero degree and {high} with absolute product greater than four. "
            f"Terminal layer entropies ranged over {entropy}. Uniform entropy is 2.197 nats. {timing_text}"
            "See the archived probability traces, empirical "
            "degree frequencies and conditional loss profiles for the timing of specialization. The fixed "
            "controls were trained independently. Some learned triples have no independently trained counterpart.\n\n"
            +"\n".join(rows))


def resource_table(per_run):
    rows = ["| Task | Arm | Backbone width | Parameters | Estimated train GFLOPs |",
            "|---|---|---:|---:|---:|"]
    for task in ("modular", "integer"):
        for arm in ("E00", "F06", "S00"):
            group = [r for r in per_run if (r["task"], r["arm"]) == (task, arm)]
            if group:
                r = group[0]
                rows.append(f"| {task} | {arm} | {r['width']} | {int(r['parameter_count']):,} | "
                            f"{float(r['estimated_flops'])/1e9:.2f} |")
    return "\n".join(rows)


def stochastic_contrasts(contrasts):
    rows=["| Task | Baseline | Pairs | Mean gain (nats) | Simultaneous 95% interval | Outcome |",
          "|---|---|---:|---:|---:|---|"]
    for r in contrasts:
        if r["arm"]=="S00":
            rows.append(f"| {r['task']} | {r['baseline']} | {r['n']}/{r['planned_pairs']} | {num(r['gain'])} | "
                        f"[{num(r['simultaneous_low'])}, {num(r['simultaneous_high'])}] | {r['classification']} |")
    return "\n".join(rows)


def descriptive_results(summary, per_run):
    lines=[]
    for task,name in (("modular","Modular addition"),("integer","Ordinary addition")):
        table=[r for r in summary if r["task"]==task and r["terminal_test_loss"]]
        arms={r["arm"]:r for r in table}
        degree_four=[r for r in table if r["arm"] in ("F09","F10","F11","F12","F13","F14")]
        if not degree_four or not {"E00","F06","S00"}.issubset(arms):
            continue
        lowest=min(degree_four,key=lambda r:float(r["terminal_test_loss"]))
        highest=max(degree_four,key=lambda r:float(r["terminal_test_loss"]))
        search=arms["S00"]
        lines.append(f"- **{name}.** The six degree-four placements ranged from "
                     f"{num(lowest['terminal_test_loss'])} nats ({lowest['arm']}) to "
                     f"{num(highest['terminal_test_loss'])} nats ({highest['arm']}). "
                     f"E00 averaged {num(arms['E00']['terminal_test_loss'])}, F06 averaged "
                     f"{num(arms['F06']['terminal_test_loss'])}, and S00 averaged "
                     f"{num(search['terminal_test_loss'])} nats. Validation selected initialization in "
                     f"{search['best_at_initialization']} of {search['n']} S00 runs.")
    if per_run:
        count=sum(float(r["terminal_test_accuracy"])>=.5 for r in per_run)
        maximum=max(float(r["terminal_test_accuracy"]) for r in per_run)
        lines.extend(["",f"{count} of {len(per_run)} runs reached 50% terminal test accuracy. "
                         f"The highest terminal accuracy was {100*maximum:.1f}%."])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--repository",type=Path)
    args=parser.parse_args()
    root=args.root
    out=root/"analysis"
    manifest=read_json(root/"manifest.json")
    evaluation=read_json(root/"evaluation.json")
    audit=read_json(out/"audit.json")
    intervention=read_json(root/"intervention/results.json")
    representation=read_json(out/"representation_status.json")
    summary=table(out/"summary.csv")
    contrasts=table(out/"contrasts.csv")
    per_run=table(out/"per_run.csv")
    assert len(contrasts)==58 and len(per_run)==audit["trained"]
    result_text, supports=contrasts_text(contrasts)
    description=descriptive_results(summary,per_run)
    proposed=("A separately frozen experiment on fresh splits and seeds could confirm the specific observed "
              "Euclidean-baseline advantages." if supports else "The next scientific priority is to understand "
              "scalar-model fit, class-wise phase error and decoder capacity before a fresh confirmation or "
              "higher-dimensional sweep.")
    evidence=(
        f"{audit['trained']} of {audit['planned']} runs were trained, evaluated and audited, with "
        f"{audit['failed']} recorded failures. All completed runs had {manifest['config']['stopping']['steps']:,} updates. "
        f"The checkpoint index contains {audit['checkpoint_count']:,} model/optimizer packets and "
        f"the paired table contains {audit['complete_pairs']} measured seed differences."
    )
    notes=f"""# Phase I Attempt 3 results

{evidence}

## Protocol

This exploratory experiment reused the original split and eight paired seeds.
All arms used categorical inputs, the original Gaussian backbone
initialization, fixed updates and zero-decay Adam in FP32. The two controls
are Euclidean E00 and the original degree-one toroidal F06. The fixed arms
trained independently. The stochastic arm used a single sampled integer
triple per batch, with one exact conditional enumeration for each scheduled
logit update and independently stepped Adam states. The terminal MAP
endpoint is primary and the earliest minimum-validation MAP checkpoint is
secondary. The stochastic arm used additional forward computations at each
post-warm-up update. See the [implementation record](notes/attempt3/IMPLEMENTATION.md).

{resource_table(per_run)}

## Main outcomes

{case_lines(contrasts)}

{result_text}

{description}

The fixed-degree grid is targeted, and repeated comparisons use a simultaneous
95% Bonferroni-adjusted paired Student interval family of size 58. The
one-sided sign sensitivity measures the direction of paired differences
relative to 0.05 nats and uses Holm adjustment across the planned family.
With eight independent pairs, the smallest unadjusted sign-test p-value is
1/256. The complete per-run exports retain both
endpoints, all seed values and 50%, 90% and 99% accuracy attainment fractions
in the configuration summary. A practical gain against F06 is an
architectural result. The MTLRH comparison is against E00.

{outcome_lines(summary)}

## Degree selection

{stochastic_contrasts(contrasts)}

{degree_text(root,out,per_run)}

## Mechanistic analysis

{mechanism_text(out,per_run)}

The representation analysis saved {representation['spectral_table_rows']:,}
spectral table records and {representation['latent_stage_rows']:,} latent
stage records. Small groups use the prespecified seeds and the
best, median and worst validation-ranked runs. The dense probe uses
{representation['dense_grid']:,} input points.

## Separate archive intervention

{intervention_text(intervention)}

## Interpretation and limits

The estimates reflect seed variation on a single reused split. The degree
grid was informed by earlier observations. Different fixed triples with
the same composition degree can learn different functions. Common harmonic
coherence alone leaves other parts of the computation unidentified. Step
matching holds sample exposure and optimizer updates fixed. The extra
stochastic work and differing gradient magnitudes complicate comparisons
of geometry, parameterization and compute.

{proposed}

## Artifacts and reproduction

Durable checkpoints are in {root / 'runs'} on willbanks. The complete
machine-readable archive index is {out / 'checkpoint-index.csv'} and lists
paths relative to the run root, roles, bytes, SHA-256 and resume
availability. Each packet includes model weights, optimizer moments, RNG
stream fingerprints, metrics and validation selection. Trajectories and
mechanistic NPZ files are under the durable root. The analysis directory
contains `terminal_endpoints.pdf`, `paired_gains.pdf`,
`terminal_vs_selected.pdf`, `learning_and_resources.pdf`,
`harmonic_and_phase_evolution.pdf`, `processor_and_class_separation.pdf`,
and `degree_selection.pdf`.
The [frozen manifest](results/attempt3/manifest.json) records the actual
commands and runtime.
"""
    if evaluation["failures"]:
        notes+="\n## Failures\n\n"+"\n".join(
            f"- {row['run_id']}: {row['last'].get('reason','Recorded failure')}."
            for row in evaluation["failures"])+"\n"
    (out/"REPORT-ATTEMPT3.md").write_text(notes)
    (out/"SCIENTIFIC-NOTE.md").write_text(f"""# Phase I Attempt 3 scientific note

{evidence}

A degree-one circle processor can learn a finite approximation to a higher
harmonic. Realizing it as a circle map over the full domain requires a different
degree. We compared 14 independently trained integer triples and a stochastic
selector with the original Euclidean and degree-one models, all at intrinsic
dimension one. The selector trained a shared backbone using integer draws.
Its validation and test predictions used the saved modal triple.

{case_lines(contrasts)}

{result_text}

{description}

{stochastic_contrasts(contrasts)}

Positive gain is a reduction in terminal test cross-entropy. The inference
uses paired Student intervals adjusted over all 58 planned contrasts. A
gain must exceed 0.05 nats at the lower simultaneous limit to clear the
practical threshold. The comparison against E00 bears on MTLRH. F06 isolates
a comparison within the toroidal architecture family.

{mechanism_text(out,per_run)}

The run grid was motivated by earlier results from the same split and
seeds. This reuse makes the work exploratory. The stochastic models share
weights across integer triples and use extra forward evaluations. The
experiment holds updates and batch exposure fixed. The separate archived
embedding probes isolate settings for testing the downstream maps and
decoders of one representation. The [full report](../../REPORT-ATTEMPT3.md)
contains all arm-level endpoints and the archive probe outcomes.

{proposed}
""")
    if args.repository:
        repo=args.repository
        result=repo/"results/attempt3"
        for name in ("audit.json","summary.csv","contrasts.csv","paired_seeds.csv","per_run.csv"):
            if (out/name).is_file():
                copy_atomically(out/name,result/name)
        if (root/"intervention/per_run.csv").is_file():
            copy_atomically(root/"intervention/per_run.csv",result/"intervention.csv")
        copy_atomically(out/"REPORT-ATTEMPT3.md",repo/"REPORT-ATTEMPT3.md")
        copy_atomically(out/"SCIENTIFIC-NOTE.md",repo/"notes/attempt3/SCIENTIFIC-NOTE.md")
    print("Published audited Attempt 3 report and scientific note",flush=True)


if __name__=="__main__":
    main()
