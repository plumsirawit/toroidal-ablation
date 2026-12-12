#!/usr/bin/env bash
# Lightweight login-node monitoring. The workloads execute in Slurm.
set -euo pipefail

gate="${1:?Gate 0 Slurm ID is required}"
tranche="${2:?Validation Slurm ID is required}"
summary="${3:?Summary Slurm ID is required}"
for id in "$gate" "$tranche" "$summary"; do
    [[ "$id" =~ ^[0-9]+$ ]] || exit 2
done
base="$PWD/outputs/phase2/a"
exec >>"$base/logs/watcher-$gate.log" 2>&1

send_report() {
    local subject="$1" body="$2"
    {
        printf 'To: work@sirawit.space\nSubject: [Toroidal 2A] %s\n' "$subject"
        printf 'Content-Type: text/plain; charset=UTF-8\n\n%s\n' "$body"
    } | timeout 20 /usr/sbin/sendmail -t -oi
}

report_until_sent() {
    local subject="$1" body="$2"
    printf '%s %s\n' "$(date -Is)" "$subject"
    until send_report "$subject" "$body"; do
        printf '%s Euler relay did not accept mail. Retrying in five minutes.\n' "$(date -Is)"
        sleep 300
    done
    printf '%s Euler relay accepted mail.\n' "$(date -Is)"
}

last_heartbeat="$SECONDS"
while true; do
    states="$(timeout 30 sacct -n -X -P -j "$gate,$tranche,$summary" -o JobIDRaw,State,ExitCode 2>&1)" || {
        printf '%s Scheduler query failed: %s\n' "$(date -Is)" "$states"
        sleep 180
        continue
    }
    printf '%s\n%s\n' "$(date -Is)" "$states"
    while IFS='|' read -r job state code; do
        case "$state" in
            CANCELLED*|FAILED*|TIMEOUT*|NODE_FAIL*|OUT_OF_MEMORY*|PREEMPTED*|BOOT_FAIL*|DEADLINE*)
                report_until_sent "Euler job $job ended as $state" \
                    "Slurm exit status $code. See $base/logs. The dependent stages require success, and completed checkpoint packets remain on Euler."
                exit 0
                ;;
        esac
        if [[ "$job" == "$summary" && "$state" == "COMPLETED" ]]; then
            report_until_sent "Validation report is available" \
                "The validation-only summary and learning curves are in results/phase2/a on Euler. The test split was not evaluated. Gate 0 $gate, tranche $tranche, report $summary."
            exit 0
        fi
    done <<<"$states"
    if ((SECONDS - last_heartbeat >= 10800)); then
        if send_report "Euler scheduler and validation progress" \
            "Slurm status (job, state, exit code): $states. Logs and checkpoints are under $base."; then
            last_heartbeat="$SECONDS"
        fi
    fi
    sleep 180
done
