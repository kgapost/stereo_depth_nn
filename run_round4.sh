#!/usr/bin/env bash
# Round 4: the first training of the blind-spot module.
#
# Everything before this round measured the OPPORTUNITY. scripts/blind_spot_bracket.py
# established, on existing checkpoints and without training anything:
#
#   * blind spots are ~20% of valid pixels on the val environment but 37.9-44.2%
#     of reported depth MAE across 7 checkpoints -- so an improvement confined
#     to them is diluted ~5x in the pooled number everyone quotes;
#   * the non-learned floor is ZERO. Classic background scanline fill makes the
#     pooled metric WORSE on 6 of 7 runs, and raw prediction beats it inside the
#     blind spots themselves on 5 of 7. There is no cheap baseline to beat,
#     which is the whole reason a learned module is worth building;
#   * ~94% of the prize is occlusion, not out-of-frame. out_of_frame already
#     scores F1 0.92 from the rule `x - d < 0` alone and its depth MAE
#     (0.90-1.14 m) is at or below the visible stratum; occluded scores F1
#     0.18-0.37 from the forward-warp test, and that is the number to beat.
#
# This round is where the method has to actually deliver. Nothing in the paper's
# argument survives if the module cannot move the blind stratum.
#
# THE NUMBER TO BEAT. runs_v3/siam2d_2dun_fxb_full_seed42/best.pth, measured by
# the bracket at augment=False:
#
#      blind-stratum depth MAE   2.6455 m    <- the target
#      pooled depth MAE <30 m    1.1923 m
#      oracle (GT inside blind)  0.0000 m    <- the ceiling
#
# All three jobs bolt onto that exact checkpoint, so the baseline is shared and
# the comparison is against a frozen, already-measured quantity.
#
# VALIDATION IS NOW UN-AUGMENTED. --val-augment defaults to 'off' as of
# 2026-12-02, so these runs score on a deterministic val set and the bracket's
# 2.6455 is directly comparable. Every number from Rounds 1-3 was measured
# under random crops and jitter and belongs to a different metric. Do not put a
# Round 3 val number and a Round 4 val number in the same column.

set -u -o pipefail

PY=${PY:-/home/kapost/stereo_depth_nn/stereo_env/bin/python}
TRAIN=${TRAIN:-/home/kapost/stereo_depth_nn/train_tartanair.py}
DATA=${DATA:-/home/kapost/datasets/tartanair}
ROOT=${ROOT:-/home/kapost/stereo_depth_nn/runs_v4}
BASE=${BASE:-/home/kapost/stereo_depth_nn/runs_v3/siam2d_2dun_fxb_full_seed42/best.pth}

# --workers 8 for the reason run_round3.sh documents at length: the worker count
# is part of the augmentation stream, not just a speed dial. Kept at 8 so these
# runs share Round 3's train-time stream.
#
# --data-fraction 0.5 / --epochs 20 is a deliberate choice, not a shortcut. The
# module is 0.05M parameters fitting a residual on ~20% of pixels behind a
# frozen backbone; it does not need 55k windows x 40 epochs, and the baseline it
# is measured against is a fixed checkpoint, so the comparison does not depend
# on how much data the module itself saw. --patience 5 stops a job that has
# stopped improving rather than burning the GPU to a fixed epoch count.
#
# --select-on val_blind_mae and --eval-at-init are the two settings that make
# this round answerable, and both were missing from the first launch (12:23,
# abandoned at epoch 3 after ~25 min; its log is kept as
# bs_2dun_frozen_seed42_preinstrument/ and has no blind columns at all):
#
#   --select-on val_blind_mae  best.pth is picked on the blind stratum. On
#     pooled val_epe it would be picked for a quantity that dilutes the
#     method's whole effect ~5x -- i.e. largely on noise.
#   --eval-at-init  logs an epoch -1 row before the first optimiser step. With
#     --freeze-base and a zero-initialised fill conv, an untrained module
#     reproduces its backbone EXACTLY, so that row is the baseline's own score
#     on the identical val windows, crop, sampling and seed. It replaces the
#     bracket's 2.6455 m -- measured on a different val subset -- with a
#     matched control, which is the difference between "we think we beat it"
#     and "we beat it on the same pixels". Job 3 is unfrozen, so its epoch -1
#     row is the same backbone but the later rows no longer isolate the module.
COMMON="--data $DATA --bs 8 --loss logl1 --crop 480x640 --amp \
        --workers 8 --eval-every 1 --data-fraction 0.5 --epochs 20 \
        --patience 5 --seed 42 --select-on val_blind_mae --eval-at-init"
MAX_ATTEMPTS=5

. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/scripts/queue_lib.sh"
queue_init

echo "[$(date -Is)] ===== Round 4 queue starting ====="

# ---------------------------------------------------------------------------
# Job 1 (~3 h): THE ISOLATION RUN. Frozen base, detection head trained, gated
# fill trained, and --loss-w-blind 0 so the disparity loss is untouched.
#
# This is the configuration to report first, for two reasons. It isolates the
# module -- any change in the blind stratum is the module's doing and not a
# backbone that drifted -- and it is the form that transfers to a public
# pretrained backbone, which is the answer to the reviewer who says "your
# baseline is homegrown".
#
# --loss-w-blind 0 is the module's default and matters here: with it at 0,
# enabling the blind-spot labels changes the disparity objective not at all.
# The fill still learns, from the ordinary disparity loss flowing through the
# gate. So job 1 answers "does a gated, warp-residual-fed module help?" without
# confounding it with "does re-weighting the loss toward blind pixels help?".
#
# Two things to look for in log.csv beyond the headline:
#   * val_vis_mae is a GUARD, not a second objective. The gated residual
#     cannot change a visible pixel by construction, so if that column moves
#     at all, the gate is broken and the run is void -- it is not a trade-off
#     to write up;
#   * val_occ_f1 is the other half of the method. The forward-warp test that
#     generates the labels scores 0.18-0.37 on the occluded channel, so that
#     band is what a learned detector has to clear to be worth having.
#     out_of_frame is excluded from this score on purpose: it is computed from
#     `x - d < 0` and handed to the module as an input, so scoring it would
#     report our own arithmetic back as a result.
# ---------------------------------------------------------------------------
run_job bs_2dun_frozen_seed42 \
    --model bs_siam2d_2dun_fxb $COMMON \
    --blind-spots --freeze-base --init "$BASE" \
    --lr 1e-3 --loss-w-det 1.0 --loss-w-blind 0.0

# ---------------------------------------------------------------------------
# Job 2 (~3 h): THE LOSS ABLATION. Identical to job 1 but --loss-w-blind 1.0,
# which adds an L1 term computed only inside the blind mask.
#
# Job 1 minus job 2 is the entire value of the occlusion-aware loss, with
# architecture, data, seed and schedule held fixed. If the delta is inside seed
# noise the paper should say so and drop the term rather than list it as a
# contribution.
#
# Gradient matching is deliberately NOT repeated inside the blind mask (see
# losses.py). The mask's boundary IS the occlusion edge, so a neighbourhood
# smoothness term restricted to it would penalise the depth discontinuity that
# defines a blind spot -- it would push the wrong way.
# ---------------------------------------------------------------------------
run_job bs_2dun_frozen_wblind_seed42 \
    --model bs_siam2d_2dun_fxb $COMMON \
    --blind-spots --freeze-base --init "$BASE" \
    --lr 1e-3 --loss-w-det 1.0 --loss-w-blind 1.0

# ---------------------------------------------------------------------------
# Job 3 (~4 h): THE UNFROZEN RUN, at lr 1e-4 rather than 1e-3 -- the backbone
# arrives from epoch 75 of a converged 100-epoch run, and 1e-3 would knock it
# off that optimum before the module has learned anything useful.
#
# This is the upper bound on what the method can do, and the one number that is
# NOT a clean attribution: a gain here can come from the module or from 20 more
# epochs of backbone training. That is exactly why jobs 1-2 run first. If job 3
# beats job 1 by a lot, the honest control is 20 more epochs of the PLAIN
# backbone at lr 1e-4 and no module, which is not queued here because it is
# only worth 3 GPU-hours once job 3 shows a gap worth explaining.
# ---------------------------------------------------------------------------
run_job bs_2dun_finetune_seed42 \
    --model bs_siam2d_2dun_fxb $COMMON \
    --blind-spots --init "$BASE" \
    --lr 1e-4 --loss-w-det 1.0 --loss-w-blind 0.0

echo "[$(date -Is)] ===== Round 4 queue finished ====="
echo "Next: scripts/blind_spot_bracket.py on each best.pth with --model"
echo "bs_siam2d_2dun_fxb, to get the per-stratum numbers the pooled metric hides."
