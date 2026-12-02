#!/usr/bin/env bash
# Regression tests for scripts/queue_lib.sh.
#
# run_round3.sh has claimed since Round 3 that the queue machinery is "regression
# tested by scripts/test_queue_logic.sh". That file did not exist. The gap was
# found 2026-12-02, at the same time as the --init/--resume bug this file's
# fourth test covers -- a bug that would have made every Round 4 job die on its
# first reboot. An untested queue is how 36 GPU-hours go missing quietly.
#
# Everything here runs against a throwaway ROOT with a stub trainer, so no GPU,
# no dataset and no real run is involved. Each test drives run_job exactly as a
# queue script does.

set -u -o pipefail

HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

fails=0
pass () { echo "  PASS  $1${2:+  [$2]}"; }
fail () { echo "  FAIL  $1${2:+  [$2]}"; fails=$((fails + 1)); }
check () { [ "$2" = "$3" ] && pass "$1" "$2" || fail "$1" "got '$2' want '$3'"; }

# A stub trainer. It records the argv it was handed, then fakes `--epochs`
# worth of log.csv rows unless STUB_EPOCHS overrides how far it gets (which is
# how a crash mid-run is simulated). STUB_RC sets its exit code.
cat > "$TMP/stub_train.sh" <<'STUB'
#!/usr/bin/env bash
out=""; target=0; prev=""
for a in "$@"; do
    [ "$prev" = "--out" ] && out="$a"
    [ "$prev" = "--epochs" ] && target="$a"
    prev="$a"
done
mkdir -p "$out"
printf '%s\n' "$*" >> "$out/argv.log"
n=${STUB_EPOCHS:-$target}
[ -f "$out/log.csv" ] || echo "epoch,train_loss,val_epe,val_d1,val_depth_mae_30m,lr,seconds" > "$out/log.csv"
for i in $(seq 0 $((n - 1))); do
    echo "$i,0.5,2.0,14.0,1.2,1e-3,100" >> "$out/log.csv"
done
touch "$out/last.pth"
exit ${STUB_RC:-0}
STUB
chmod +x "$TMP/stub_train.sh"

# queue_lib invokes "$PY" "$TRAIN"; point PY at the stub and TRAIN at a no-op
# argument so the stub sees the real argv in "$@".
export PY="$TMP/stub_train.sh"
export TRAIN="--stub"
export DATA="$TMP/data"
export NEED_VRAM_MIB=0       # no GPU here
export VRAM_WAIT_MIN=0

run_queue () {               # run_queue <root> <job-name> <args...>
    ROOT="$1"; shift
    local name="$1"; shift
    ( set +u; . "$HERE/queue_lib.sh"; queue_init >/dev/null 2>&1; \
      run_job "$name" "$@" ) 2>&1
}

echo "queue_lib.sh regression tests"

# -- 1. a clean run starts, completes, and writes the done sentinel ----------
R="$TMP/r1"
out=$(run_queue "$R" job --epochs 3 --model x)
[ -f "$R/job/.queue_done" ] && pass "clean run writes .queue_done" \
    || fail "clean run writes .queue_done"
check "clean run reports START" "$(grep -c 'START job' <<<"$out")" 1

# -- 2. re-running a finished job SKIPs and does not re-invoke the trainer ---
before=$(wc -l < "$R/job/argv.log")
out=$(run_queue "$R" job --epochs 3 --model x)
after=$(wc -l < "$R/job/argv.log")
check "finished job SKIPs" "$(grep -c 'SKIP  job' <<<"$out")" 1
check "SKIP does not re-invoke the trainer" "$before" "$after"

# -- 3. a job that stopped short RESUMEs with --resume ----------------------
R="$TMP/r3"
STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job --epochs 3 --model x >/dev/null
out=$(run_queue "$R" job --epochs 3 --model x)
check "partial job RESUMEs" "$(grep -c 'RESUME job at epoch 1/3' <<<"$out")" 1
grep -q -- "--resume $R/job/last.pth" "$R/job/argv.log" \
    && pass "resume passes --resume last.pth" \
    || fail "resume passes --resume last.pth"

# -- 4. THE BUG: --init must be dropped on resume, never sent with --resume --
# The trainer rejects --init together with --resume by design (--init warm-starts
# weights, --resume restores weights+optimiser+epoch; honouring both would
# discard the resumed state). The caller passes one fixed argument list for the
# first attempt and every resume, so without the strip a warm-started job dies
# on its first reboot and burns every attempt on instant failures.
R="$TMP/r4"
STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job \
    --epochs 3 --model bs_x --init /some/base.pth >/dev/null
grep -q -- "--init /some/base.pth" "$R/job/argv.log" \
    && pass "first attempt DOES pass --init" \
    || fail "first attempt DOES pass --init"
run_queue "$R" job --epochs 3 --model bs_x --init /some/base.pth >/dev/null
resume_line=$(tail -1 "$R/job/argv.log")
grep -q -- "--resume" <<<"$resume_line" \
    && pass "resume line has --resume" || fail "resume line has --resume"
grep -q -- "--init" <<<"$resume_line" \
    && fail "resume line must NOT have --init" "$resume_line" \
    || pass "resume line drops --init"
# The rest of the argument list must survive the strip untouched.
grep -q -- "--model bs_x" <<<"$resume_line" \
    && pass "strip keeps the other arguments" \
    || fail "strip keeps the other arguments" "$resume_line"

# -- 5. --init=path (equals form) is dropped too ----------------------------
R="$TMP/r5"
STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job \
    --epochs 3 --model bs_x --init=/some/base.pth >/dev/null
run_queue "$R" job --epochs 3 --model bs_x --init=/some/base.pth >/dev/null
grep -q -- "--init=" <<<"$(tail -1 "$R/job/argv.log")" \
    && fail "equals-form --init is dropped" || pass "equals-form --init is dropped"

# -- 6. fruitless resumes hit MAX_ATTEMPTS and GIVE UP ----------------------
# A job that gains no epochs must stop being retried, rather than looping until
# someone notices the GPU has been busy all night doing nothing.
R="$TMP/r6"
export MAX_ATTEMPTS=3
STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job --epochs 9 --model x >/dev/null
for _ in 1 2 3; do
    STUB_EPOCHS=0 STUB_RC=1 run_queue "$R" job --epochs 9 --model x >/dev/null
done
out=$(run_queue "$R" job --epochs 9 --model x)
check "fruitless resumes GIVE UP" "$(grep -c 'GIVE UP job' <<<"$out")" 1
unset MAX_ATTEMPTS

# -- 7. a job that DID gain epochs resets the attempt counter ---------------
R="$TMP/r7"
export MAX_ATTEMPTS=2
STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job --epochs 9 --model x >/dev/null
STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job --epochs 9 --model x >/dev/null
# log.csv has grown each time, so progress is real and attempts reset.
out=$(STUB_EPOCHS=1 STUB_RC=1 run_queue "$R" job --epochs 9 --model x)
check "progress resets the attempt counter" "$(grep -c 'GIVE UP' <<<"$out")" 0
unset MAX_ATTEMPTS

# -- 8. a log.csv already at the target backfills the sentinel --------------
R="$TMP/r8"
mkdir -p "$R/job"
echo "epoch,train_loss,val_epe,val_d1,val_depth_mae_30m,lr,seconds" > "$R/job/log.csv"
for i in 0 1 2; do echo "$i,0.5,2.0,14.0,1.2,1e-3,100" >> "$R/job/log.csv"; done
out=$(run_queue "$R" job --epochs 3 --model x)
check "complete log.csv backfills the sentinel" \
    "$(grep -c 'already has 3/3' <<<"$out")" 1
[ -f "$R/job/.queue_done" ] && pass "backfilled sentinel exists" \
    || fail "backfilled sentinel exists"

# -- 9. epochs_done returns ONE integer for every log.csv state -------------
# `grep -c` exits 1 on a zero count, so `$(grep -c ... || echo 0)` emits two
# lines and every arithmetic test downstream fails with "integer expression
# expected" -- silently, evaluating false, so a crashed job restarts from
# epoch 0 instead of resuming. A header-only log.csv and a log.csv holding
# only an --eval-at-init "epoch -1" row are both states that reach it.
( set +u; . "$HERE/queue_lib.sh" ) 2>/dev/null
. "$HERE/queue_lib.sh" 2>/dev/null || true
HDR="epoch,train_loss,val_epe,val_d1,val_depth_mae_30m,lr,seconds"
d="$TMP/ed"; mkdir -p "$d"

echo "$HDR" > "$d/header_only.csv"
printf '%s\n-1,,2.0637,14.2331,1.1951,,80\n' "$HDR" > "$d/init_only.csv"
printf '%s\n-1,,2.06,14.2,1.19,,80\n0,0.41,2.07,14.3,1.14,9.9e-04,465\n' \
    "$HDR" > "$d/init_plus_one.csv"
printf '%s\n0,0.41,2.07,14.3,1.14,9.9e-04,465\n1,0.37,2.06,14.2,1.15,9.8e-04,612\n' \
    "$HDR" > "$d/two.csv"

for case_name in header_only:0 init_only:0 init_plus_one:1 two:2; do
    f=${case_name%%:*}; want=${case_name##*:}
    got=$(epochs_done "$d/$f.csv")
    lines=$(printf '%s' "$got" | wc -l)
    check "epochs_done($f) is a single integer $want" \
        "$(printf '%s' "$got" | tr '\n' '/')" "$want"
done
check "epochs_done(missing file) is 0" "$(epochs_done "$d/nope.csv")" "0"
# The arithmetic tests run_job performs must not error on any of those.
for f in header_only init_only init_plus_one two; do
    n=$(epochs_done "$d/$f.csv")
    if err=$( { [ "$n" -gt 0 ]; } 2>&1 ); then :; fi
    [ -z "$err" ] && pass "run_job's -gt test is clean for $f" \
        || fail "run_job's -gt test is clean for $f" "$err"
done

# -- 10. the lock keeps two queues off the same ROOT ------------------------
R="$TMP/r9"
mkdir -p "$R/logs"
( exec 9> "$R/.queue.lock"; flock -n 9; sleep 5 ) &
holder=$!
sleep 0.3
out=$( ( set +u; ROOT="$R"; . "$HERE/queue_lib.sh"; queue_init ) 2>&1 || true )
check "second queue is locked out" \
    "$(grep -c 'another queue already holds' <<<"$out")" 1
kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null || true

echo
echo "$fails failure(s)"
[ "$fails" -eq 0 ]
