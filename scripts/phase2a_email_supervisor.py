"""Email the Phase 2A Slurm lifecycle and validation report using Euler's relay."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
import fcntl
from io import StringIO
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/phase2/a"
RESULTS = ROOT / "results/phase2/a"
SUPERVISION = OUTPUT / "supervision"
STAGES = ("Gate 0", "Validation training", "Validation summary")
TERMINAL_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
    "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}
REPORT_LINK = "https://github.com/plumsirawit/toroidal-ablation/blob/phase2a/REPORT-PHASE2-A.md"
MAX_PLOT_BYTES = 256 * 1024


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def job_status(jobs):
    result = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-j", ",".join(jobs),
         "-o", "JobIDRaw,State,ExitCode,Elapsed"],
        check=True, capture_output=True, text=True, timeout=25,
    )
    states = {}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) == 4 and fields[0] in jobs and fields[1].strip():
            job, status, code, elapsed = fields
            states[job] = (status.split()[0].rstrip("+"), code, elapsed)
    return states


def read_json(path):
    return json.loads(path.read_text())


def run_progress():
    manifest = read_json(OUTPUT / "manifest.json")
    specs = [spec for spec in manifest["runs"] if spec["tranche"]]
    target = manifest["config"]["updates"]
    completed, active, failed = [], [], []
    for spec in specs:
        run_id = spec["id"]
        run = OUTPUT / "runs" / run_id
        try:
            metrics = read_json(run / "complete.json")
        except FileNotFoundError:
            if (run / "error.json").exists():
                failed.append(run_id)
            try:
                index = read_json(run / "checkpoint-index.json")
                active.append((run_id, index["latest"]))
            except FileNotFoundError:
                pass
        else:
            terminal, selected = metrics["terminal"], metrics["selected"]
            if terminal["step"] != target:
                raise RuntimeError(f"Unexpected terminal step in {run_id}")
            completed.append(dict(task=spec["task"], k=spec["k"], seed=spec["seed"],
                                  steps=terminal["step"], train_loss=terminal["train"]["loss"],
                                  train_joint=terminal["train"]["joint"],
                                  validation_loss=terminal["validation"]["loss"],
                                  validation_joint=terminal["validation"]["joint"],
                                  best_step=selected["step"],
                                  best_validation_loss=selected["validation"]["loss"],
                                  train_seconds=terminal["train_seconds"]))
    return len(specs), target, completed, active, failed


def validation_brief(completed, expected):
    paired = defaultdict(dict)
    for row in completed:
        paired[row["task"]][row["seed"], row["k"]] = row
    lines = [
        "TERMINAL VALIDATION RESULTS",
        f"Completed trajectories: {len(completed)}/{expected}. Cross-entropy is in nats per component.",
        "Both arms use a two-block d=16 transformer. k counts periodic coordinates.",
        "The modular tasks sum four categorical operands in one, two or three components modulo five.",
        "A-add-3 uses ordinary rank-three addition. All arms share the frozen grouped splits and budget.",
        "Values average the seeds for which both k=0 and k=2 completed.",
        "",
    ]
    for task, runs in sorted(paired.items()):
        seeds = sorted({seed for seed, k in runs if (seed, 0) in runs and (seed, 2) in runs})
        if not seeds:
            continue
        baseline = [runs[seed, 0] for seed in seeds]
        periodic = [runs[seed, 2] for seed in seeds]
        losses = [mean(row["validation_loss"] for row in arm) for arm in (baseline, periodic)]
        accuracy = [mean(row["validation_joint"] for row in arm) for arm in (baseline, periodic)]
        train_accuracy = [mean(row["train_joint"] for row in arm) for arm in (baseline, periodic)]
        gains = [a["validation_loss"] - b["validation_loss"] for a, b in zip(baseline, periodic)]
        preferred = "k=2" if losses[1] < losses[0] else "k=0" if losses[0] < losses[1] else "tie"
        lines.extend([
            f"{task} ({len(seeds)} seed pairs)",
            f"  Mean validation loss (k=0 / k=2)     {losses[0]:.4f} / {losses[1]:.4f}",
            f"  Mean validation joint accuracy      {accuracy[0]:.2%} / {accuracy[1]:.2%}",
            f"  Mean training joint accuracy        {train_accuracy[0]:.2%} / {train_accuracy[1]:.2%}",
            f"  Paired loss gain for k=2             {mean(gains):+.4f}",
            f"  Lower mean validation loss           {preferred} ({sum(gain > 0 for gain in gains)}/{len(seeds)} pairs favor k=2)",
            "",
        ])
    lines.append("These are descriptive validation comparisons for d=16 and the first tranche. "
                 "Confirmatory test evaluation and the remaining 384 runs are held at the approval gate.")
    return "\n".join(lines)


def report_parts(jobs, states, message, final):
    expected, target, completed, active, failed = run_progress()
    lines = [f"Euler update at {now()}", "", message, ""]
    for stage, job in zip(STAGES, jobs):
        state, code, elapsed = states.get(job, ("awaiting accounting", "—", "—"))
        lines.append(f"{stage} {job} | {state} | exit {code} | elapsed {elapsed}")
    lines.extend(["", f"Validation trajectories complete: {len(completed)}/{expected}.",
                  f"Each trajectory targets {target:,} optimizer steps."])
    if active:
        lines.append("Latest saved steps for unfinished trajectories")
        lines.extend(f"  {run}: {step:,}" for run, step in active)
    if failed:
        lines.extend(["", "Recorded run errors", *failed])
    if final:
        lines.extend(["", validation_brief(completed, expected)])
        report = RESULTS / "VALIDATION.md"
        if states.get(jobs[-1], ("",))[0] == "COMPLETED" and report.is_file():
            lines.extend(["", "FULL VALIDATION REPORT", "", report.read_text()])
        else:
            lines.extend(["", "The validation-summary job did not publish a complete report. "
                               "The terminal metrics above use completed runs."])
        for stage, job, prefix in zip(STAGES, jobs, ("gate0", "tranche", "summary")):
            state = states.get(job, ("",))[0]
            log = OUTPUT / "logs" / f"{prefix}-{job}.log"
            if state in TERMINAL_STATES - {"COMPLETED", "CANCELLED"} and log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 8000))
                    excerpt = stream.read().decode("utf-8", errors="replace").splitlines()[-32:]
                lines.extend(["", f"{stage} log excerpt", *excerpt])
    lines.extend(["", f"Phase 2A protocol and recovery report: {REPORT_LINK}",
                  "Run logs and full artifacts remain on Euler."])
    return "\n".join(lines), completed


def send_mail(subject, body, completed=(), final=False, summary_ok=False):
    mail = EmailMessage()
    mail["To"] = "work@sirawit.space"
    mail["Subject"] = f"[Toroidal 2A] {subject}"
    mail["Date"] = formatdate(localtime=True)
    mail["Message-ID"] = make_msgid()
    mail.set_content(body)
    if final:
        mail.add_attachment(body, subtype="markdown", filename="PHASE2A-VALIDATION-REPORT.md")
    if final and completed:
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(completed[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(completed)
        mail.add_attachment(buffer.getvalue(), subtype="csv", filename="terminal_validation_metrics.csv")
    if final and summary_ok:
        for name in ("accuracy_baselines.csv", "validation_paired_seeds.csv",
                     "embedding_character_ranks.csv", "query_diagnostics.csv"):
            path = RESULTS / name
            if path.is_file():
                mail.add_attachment(path.read_text(), subtype="csv", filename=name)
        for name in ("validation_loss_by_update.png", "validation_accuracy_by_compute.png"):
            path = RESULTS / name
            if path.is_file() and path.stat().st_size <= MAX_PLOT_BYTES:
                mail.add_attachment(path.read_bytes(), maintype="image", subtype="png", filename=name)
    subprocess.run(["/usr/sbin/sendmail", "-t", "-oi"], input=mail.as_bytes(),
                   check=True, timeout=30)


def save_state(path, state):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def poll(jobs, state_path, final_only):
    states = job_status(jobs)
    # A second instance in Slurm supplies fallback delivery. Serialize updates
    # so both processes can observe completion without sending a second email.
    with state_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(state_path) if state_path.exists() else {}
        if state.get("final_sent"):
            return True
        expected, _, completed, _, _ = run_progress()
        status = {job: fields[0] for job, fields in states.items()}
        all_terminal = all(status.get(job) in TERMINAL_STATES for job in jobs)
        success = status.get(jobs[-1]) == "COMPLETED"
        if all_terminal:
            subject = "Validation report and conclusions" if success else "Euler jobs stopped — results and failure details"
            message = "The validation summary is complete." if success else "A stage ended unsuccessfully. The completed metrics and available log details are below."
        elif final_only:
            return False
        elif (not state or status != state.get("status")
              or len(completed) // 8 > state.get("completed", 0) // 8
              or time.time() - state.get("sent_at", 0) >= 1800):
            subject = f"Euler progress — {len(completed)}/{expected} runs complete"
            message = ("The detached supervisor is active and will email results."
                       if not state else "The detached supervisor is tracking the current Slurm chain.")
        else:
            return False
        body, metrics = report_parts(jobs, states, message, all_terminal)
        send_mail(subject, body, metrics, final=all_terminal, summary_ok=success)
        save_state(state_path, dict(final_sent=all_terminal, completed=len(metrics),
                                   status=status, sent_at=time.time()))
        print(f"{now()} Euler relay accepted: {subject}", flush=True)
        return all_terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs=3, metavar="JOB_ID")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not all(job.isdecimal() for job in args.jobs):
        parser.error("expected numeric Slurm job IDs")
    state = SUPERVISION / f"notification-{args.jobs[1]}.json"
    if args.preview:
        print(report_parts(args.jobs, {}, "Preview of the email body", final=True)[0])
        return
    SUPERVISION.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            if poll(args.jobs, state, args.final_only):
                return
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
            print(f"{now()} Poll or email failed. Retrying in 60 seconds. {error}", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
