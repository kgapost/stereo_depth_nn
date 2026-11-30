#!/usr/bin/env bash
# TempoBandNet's seed repeats - the noise-floor measurement Round 3 deferred.
#
# WHY THIS IS THE RUN THAT MATTERS. Round 3 put error bars on siam2d_2dun_fxb
# (1.1832 / 1.2609 / 1.2159 m depth MAE over seeds 42/43/44, sd 0.039) but left
# siam2d_egomotion_fxb at n=1, on 1.3000 m. That single number is the thing the
# project's "2dun wins" claim is argued against, and it sits about one standard
# deviation from 2dun's *worst* seed. So on depth MAE the top-two ranking is
# currently unresolved, while on val EPE the same gap is ~26 sd and decisive.
# Until TempoBandNet has a spread of its own, nobody can say which of those two
# readings the paper should print. Two seeds is the minimum that answers it.
#
# SETTINGS ARE COPIED FROM ROUND 2's SEED 42, INCLUDING --workers 2. That looks
# wrong next to run_round3.sh, which deliberately raised workers to 8, so the
# reason is worth stating plainly:
#
#   * Augmentation (random crop, photometric jitter) is drawn inside the loader
#     workers from per-worker seeds, so the worker count is part of the data
#     stream, not just a speed dial. These runs exist solely to be compared
#     against seed 42's 1.3000, and seed 42 ran at --workers 2. Matching it is
#     what makes the three numbers a seed series rather than a mix of seed and
#     augmentation-stream effects.
#   * The usual cost of --workers 2 does not apply here. It starved the GPU for
#     the cheap single-frame models (~11 ms/window), which is why Round 3 raised
#     it, but TempoBandNet is 122.2 ms/window - 11x heavier - so it is
#     GPU-bound and two loader workers keep up. That is very likely why whoever
#     ran Round 2 set it to 2 for this model alone: 5 of the 6 Round 2 runs used
#     8, and this one did not.
#
# (An earlier commit message of mine claimed "every Round 2 run used 8 workers".
# That was wrong about exactly this run. The comparability argument it was
# supporting still holds where it was applied - Round 3's jobs 3-4 are 2dun and
# casc2d, both of which did use 8 - but the blanket statement was not true.)
#
# Writes into runs_v3 alongside the other noise-floor runs, so it shares their
# queue lock and cannot start while another queue is training.
#
# ~18.1 h per run at Round 2's measured 65,007 s for 40 epochs, so ~36 h total.

set -u -o pipefail

PY=${PY:-/home/kapost/stereo_depth_nn/stereo_env/bin/python}
TRAIN=${TRAIN:-/home/kapost/stereo_depth_nn/train_tartanair.py}
DATA=${DATA:-/home/kapost/datasets/tartanair}
ROOT=${ROOT:-/home/kapost/stereo_depth_nn/runs_v3}

# This box's GPU is shared with another project of the user's, and TempoBandNet
# needed 12.9 GB at these settings. Wait for headroom rather than OOM into an
# occupied card; a run deferred is picked up by the next queue launch.
NEED_VRAM_MIB=${NEED_VRAM_MIB:-14000}
VRAM_WAIT_MIN=${VRAM_WAIT_MIN:-720}

. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/scripts/queue_lib.sh"
queue_init

echo "[$(date -Is)] ===== TempoBandNet seed repeats starting ====="

for seed in 43 44; do
    run_job "siam2d_egomotion_fxb_seed${seed}" \
        --model siam2d_egomotion_fxb --data "$DATA" \
        --bs 8 --lr 1e-3 --loss logl1 --crop 480x640 --amp \
        --workers 2 --eval-every 4 \
        --window 4 --frame-stride 1 \
        --data-fraction 0.5 --epochs 40 --seed "$seed"
done

echo "[$(date -Is)] ===== TempoBandNet seed repeats finished ====="
