#!/usr/bin/env bash
# Shared machinery for this project's sequential training queues
# (run_round3.sh, run_round4.sh, ...). Sourced, never executed.
#
# A caller sets PY / TRAIN / DATA / ROOT, calls `queue_init`, then `run_job`
# once per job. All of the restart behaviour below exists because a reboot on
# 2026-11-26 killed a queue mid-epoch and it went unnoticed for six hours,
# costing more compute than the reboot.
#
# RESTART SEMANTICS. A queue script is meant to be re-runnable, including from
# a cron @reboot entry:
#
#   .queue_done present                -> SKIP  (exited 0, early stopping incl.)
#   log.csv already has --epochs rows   -> SKIP  (and backfill the sentinel)
#   last.pth present, fewer rows        -> RESUME from last.pth
#   neither                             -> START fresh
#
# The original guard was `[ -f last.pth ] && skip`, written for "don't redo
# finished work", which reads a run killed mid-flight as a finished one -- a
# re-run would have skipped the headline baseline at epoch 55 and moved on.
# Completion is therefore something a job has to *say*, not something inferred
# from a file that exists from the first checkpoint onwards.
#
# MAX_ATTEMPTS caps *fruitless* resumes (no epochs gained since the last try),
# not resumes, so a job that advances across ten reboots is never given up on
# while one dying at the same epoch cannot spin forever on the @reboot entry.
#
# NEED_VRAM_MIB, if a caller sets it, makes run_job wait for that much free GPU
# memory before launching. This box's GPU is shared with another project of the
# user's, and a training run that starts into an occupied card either OOMs
# immediately or crawls.

MAX_ATTEMPTS=${MAX_ATTEMPTS:-5}
NEED_VRAM_MIB=${NEED_VRAM_MIB:-0}
VRAM_WAIT_MIN=${VRAM_WAIT_MIN:-180}

# Rows in log.csv, not counting its header: epochs actually completed.
epochs_done () {
    local csv="$1"
    [ -f "$csv" ] || { echo 0; return; }
    # `grep -c` exits 1 when the count is 0, so the obvious
    # `n=$(grep -c ... || echo 0)` runs BOTH branches and yields "0\n0" -- two
    # lines, which every arithmetic test downstream then rejects with
    # "integer expression expected". The tests evaluate false on that error, so
    # the damage is silent and specific: a crashed job does NOT resume, it
    # restarts from epoch 0 and throws away its progress, and a finished job's
    # sentinel backfill never fires.
    #
    # Latent since Round 3 and harmless until 2026-12-02, because it needs a
    # log.csv that exists with zero data rows. The --eval-at-init row made that
    # state reachable: it writes "epoch -1" (not matched by '^[0-9]', correctly,
    # since epoch -1 is a baseline measurement and not a completed epoch), so
    # the file now exists with a header, a -1 row and nothing countable.
    #
    # `|| true` on the pipeline instead, so exactly one number is printed.
    local n
    n=$(grep -c '^[0-9]' "$csv" 2>/dev/null) || true
    case "$n" in
        ''|*[!0-9]*) n=0 ;;
    esac
    echo "$n"
}

# Only one queue at a time, across every queue script that shares a ROOT.
# Without it, a manual launch and the @reboot entry would put two trainings on
# the same GPU and the same output directory. The lock is held on fd 9 for the
# whole run and released by the kernel however the script dies, reboot included.
queue_init () {
    mkdir -p "$ROOT/logs"
    exec 9> "$ROOT/.queue.lock"
    if ! flock -n 9; then
        echo "[$(date -Is)] another queue already holds $ROOT/.queue.lock" \
             "-- this one is exiting without touching anything"
        exit 0
    fi
}

# Wait for NEED_VRAM_MIB of free GPU memory, up to VRAM_WAIT_MIN minutes.
# Returns 1 if it never frees, so the caller can skip the job rather than
# launch it into a card that cannot hold it.
wait_for_vram () {
    local need="$1" name="$2"
    [ "$need" -gt 0 ] 2>/dev/null || return 0
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
           | head -1 | tr -d ' ')
    [ -n "$free" ] || { echo "[$(date -Is)]   no nvidia-smi; not waiting"; return 0; }
    [ "$free" -ge "$need" ] && return 0

    echo "[$(date -Is)] WAIT  $name needs ${need}MiB, ${free}MiB free" \
         "-- polling every 60s for up to ${VRAM_WAIT_MIN}min"
    local i
    for ((i = 0; i < VRAM_WAIT_MIN; i++)); do
        sleep 60
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
               | head -1 | tr -d ' ')
        [ -n "$free" ] || continue
        if [ "$free" -ge "$need" ]; then
            echo "[$(date -Is)] WAIT  $name: ${free}MiB free after $((i + 1))min, proceeding"
            return 0
        fi
    done
    echo "[$(date -Is)] DEFER $name: only ${free}MiB free after ${VRAM_WAIT_MIN}min," \
         "skipping for now (re-run the queue to pick it up)"
    return 1
}

run_job () {
    local name="$1"; shift
    local out="$ROOT/$name"
    local csv="$out/log.csv"
    local done_flag="$out/.queue_done"
    local attempts_file="$out/.queue_attempts"

    # --epochs is read back out of the job's own arguments rather than passed
    # separately, so the completion test cannot drift from the setting it
    # is testing against.
    local target=0 prev=""
    for a in "$@"; do
        [ "$prev" = "--epochs" ] && target="$a"
        prev="$a"
    done

    local done_n
    done_n=$(epochs_done "$csv")

    if [ -f "$done_flag" ]; then
        echo "[$(date -Is)] SKIP  $name (finished: $(cat "$done_flag"))"
        return 0
    fi
    if [ "$target" -gt 0 ] && [ "$done_n" -ge "$target" ]; then
        echo "[$(date -Is)] SKIP  $name (log.csv already has $done_n/$target epochs)"
        echo "complete at $done_n/$target epochs (backfilled $(date -Is))" > "$done_flag"
        return 0
    fi

    local resume=()
    if [ "$done_n" -gt 0 ] && [ -f "$out/last.pth" ]; then
        local n_att=0 last_ep=-1
        [ -f "$attempts_file" ] && read -r n_att last_ep < "$attempts_file"
        [ "$done_n" -gt "$last_ep" ] && n_att=0
        if [ "$n_att" -ge "$MAX_ATTEMPTS" ]; then
            echo "[$(date -Is)] GIVE UP $name ($n_att resumes with no progress" \
                 "past epoch $done_n/$target) -- investigate before retrying"
            return 1
        fi
        wait_for_vram "$NEED_VRAM_MIB" "$name" || return 0
        echo "$((n_att + 1)) $done_n" > "$attempts_file"
        resume=(--resume "$out/last.pth")
        echo "[$(date -Is)] RESUME $name at epoch $done_n/$target" \
             "(attempt $((n_att + 1))/$MAX_ATTEMPTS)"
        # Drop --init when resuming. The trainer rejects --init together with
        # --resume via SystemExit, and rightly so: --init warm-starts weights
        # while --resume restores weights, optimiser and epoch, so honouring
        # both would silently discard the resumed state. But the caller passes
        # one fixed argument list for both the first attempt and every resume,
        # so without this a warm-started job would die on its first reboot,
        # burn all MAX_ATTEMPTS on instant failures and end in GIVE UP -- with
        # the real reason buried in the job log. Found 2026-12-02 while
        # queueing Round 4, the first round whose jobs use --init. Harmless for
        # Round 3, whose jobs pass no --init.
        local a2=() skip_next=0
        for a in "$@"; do
            if [ "$skip_next" = 1 ]; then skip_next=0; continue; fi
            if [ "$a" = "--init" ]; then skip_next=1; continue; fi
            case "$a" in --init=*) continue ;; esac
            a2+=("$a")
        done
        set -- "${a2[@]}"
    else
        wait_for_vram "$NEED_VRAM_MIB" "$name" || return 0
        mkdir -p "$out"
        echo "[$(date -Is)] START $name (0/$target epochs)"
    fi
    echo "[$(date -Is)]   args: $* ${resume[*]:-}"

    # Append, never truncate: a resumed job's earlier log is evidence too.
    "$PY" "$TRAIN" --out "$out" "$@" "${resume[@]}" \
        >> "$ROOT/logs/$name.log" 2>&1
    local rc=$?

    done_n=$(epochs_done "$csv")
    if [ "$rc" -eq 0 ]; then
        echo "finished rc=0 at $done_n/$target epochs on $(date -Is)" > "$done_flag"
    fi
    echo "[$(date -Is)] END   $name rc=$rc ($done_n/$target epochs)"
    return $rc
}
