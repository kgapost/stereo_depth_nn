#!/usr/bin/env bash
# Re-enter this project's training queues after a reboot. Installed as a cron
# @reboot entry.
#
# Why it exists: a reboot on 2026-11-26 08:32 killed a queue mid-epoch and
# nobody noticed for six hours, which cost more GPU time than the reboot. Every
# run_*.sh queue is resumable and shares one lock (scripts/queue_lib.sh), so
# re-running them all at boot is safe -- finished jobs are skipped, an
# interrupted one resumes from its checkpoint, and if a queue is somehow
# already running the rest exit without touching it.
#
# Runs each training queue in the repo root, in sorted order, sequentially.
# They share a lock, so they cannot overlap even though they run back to back.
#
# A queue is identified by the fact that it sources scripts/queue_lib.sh, which
# is exactly the set of scripts that are resumable, idempotent and safe to
# start unattended. Adding a new queue therefore needs no change here.
#
# NOT by globbing run_*.sh, which was the first version of this and was wrong:
# run_dataset_campaign.sh matches that pattern and is an interactive AirSim
# capture orchestrator. It launches the simulator, kills running instances, and
# pauses for an operator to reposition the drone between rides. At boot it would
# have hung forever waiting for an Enter that never comes, and because these run
# sequentially, every training queue behind it would never have started.
#
# Replaces the earlier round3-only round3_boot.sh.
# Remove with:  crontab -l | grep -v queue_boot | crontab -
#
# Cron gives almost no environment, so everything here is absolute.

REPO=/home/kapost/stereo_depth_nn
LOG=$REPO/runs_v3_queue.log
DATA=/home/kapost/datasets/tartanair
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PATH

note () { echo "[$(date -Is)] boot: $*" >> "$LOG"; }

note "@reboot fired (up $(cut -d' ' -f1 /proc/uptime)s), waiting for GPU and data"

# The driver is not always up when cron fires, and an autofs/NFS dataset mount
# may lag further behind. Poll both for up to 10 minutes rather than failing
# fast and leaving the GPU idle until someone logs in.
ready=0
for _ in $(seq 1 60); do
    if nvidia-smi -L > /dev/null 2>&1 && [ -d "$DATA" ]; then
        ready=1
        break
    fi
    sleep 10
done

if [ "$ready" -ne 1 ]; then
    note "gave up after 10 min: nvidia-smi=$(nvidia-smi -L > /dev/null 2>&1 && echo ok || echo fail)" \
         "data=$([ -d "$DATA" ] && echo ok || echo missing). Queues NOT started."
    exit 1
fi

mapfile -t queues < <(grep -l 'queue_lib\.sh' "$REPO"/run_*.sh 2>/dev/null | sort)
if [ ${#queues[@]} -eq 0 ]; then
    note "no training queues found in $REPO (looked for run_*.sh sourcing queue_lib.sh)"
    exit 1
fi

note "GPU and data ready; entering ${#queues[@]} queue(s): ${queues[*]##*/}"
for q in "${queues[@]}"; do
    note "--> $(basename "$q")"
    /usr/bin/env bash "$q" >> "$LOG" 2>&1
    note "<-- $(basename "$q") rc=$?"
done
note "all queues done"
