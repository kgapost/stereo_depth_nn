#!/usr/bin/env python3
"""Invariants for the blind metric: train.strata_metrics and train.validate.

Run: ./stereo_env/bin/python scripts/test_blind_spot_metric.py

The blind metric is what Round 4 onward selects and reports on, so a bug here
does not produce a crash - it produces a wrong number in a paper. Every check
below is therefore about agreement with something already trusted
(train.metrics, the bracket's definitions) or about arithmetic that can be
verified by hand.

No GPU, no dataset, no checkpoint: all tensors are constructed here.
"""

import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import metrics, strata_metrics, validate, STRATA_FIELDS  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def close(a, b, tol=1e-4):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# --------------------------------------------------------------------------
# A small, fully-specified scene. fxb = 80 px*m is TartanAir's real value, so
# the depths below are the depths this project actually works at.
# --------------------------------------------------------------------------
FXB = 80.0
H = W = 8


def scene(disp_gt=8.0, seed=0):
    """gt disparity 8 px -> 10 m depth. All pixels valid."""
    g = torch.full((1, 1, H, W), float(disp_gt))
    valid = torch.ones_like(g)
    fxb = torch.tensor([FXB])
    return g, valid, fxb


def labels(occ_cols=(), oof_cols=()):
    """A 2-channel blind-spot target: channel 0 occluded, channel 1 out_of_frame."""
    b = torch.zeros(1, 2, H, W)
    for c in occ_cols:
        b[0, 0, :, c] = 1.0
    for c in oof_cols:
        b[0, 1, :, c] = 1.0
    return b


def out_of(pred, logits=None):
    o = {"disp": pred}
    if logits is not None:
        o["blind_logits"] = logits
    return o


print("blind metric invariants")

# -- 1. the two strata partition exactly the pixels metrics() counts --------
# If this drifts, the blind and pooled numbers stop being commensurable and no
# comparison between them means anything.
g, valid, fxb = scene()
pred = g + 2.0
b = labels(occ_cols=(1, 2), oof_cols=(7,))
m = metrics(pred, g, valid, fxb)
sm = strata_metrics(out_of(pred), g, valid, b, fxb)
n_depth = m[4]
check("strata partition metrics()'s <30m pixel set",
      sm[1] + sm[3] == n_depth, f"{sm[1]}+{sm[3]} == {n_depth}")
check("blind count equals the labelled columns",
      sm[1] == 3 * H, f"{sm[1]} == {3 * H}")

# -- 2. pooled MAE is the count-weighted mean of the two strata -------------
# This is the dilution identity the whole motivation rests on; if it does not
# hold, the "43% of the error in 20% of the pixels" claim is not computable
# from these quantities.
pooled = m[2] / m[4]
recomposed = (sm[0] + sm[2]) / (sm[1] + sm[3])
check("pooled depth MAE == count-weighted mean of blind and visible",
      close(pooled, recomposed), f"{pooled:.6f} vs {recomposed:.6f}")

# -- 3. an oracle inside blind spots drives the blind metric to exactly 0 ---
# The bracket's ceiling. The blind metric must be able to express it.
pred_oracle = pred.clone()
blind_any = b.sum(dim=1, keepdim=True) > 0.5
pred_oracle = torch.where(blind_any, g, pred)
sm_o = strata_metrics(out_of(pred_oracle), g, valid, b, fxb)
check("oracle inside blind spots -> blind MAE exactly 0",
      sm_o[0] == 0.0, f"{sm_o[0]}")
check("oracle does not touch the visible stratum",
      close(sm_o[2], sm[2]), f"{sm_o[2]:.4f} vs {sm[2]:.4f}")

# -- 4. the blind metric is NOT diluted; the pooled one is -----------------
# Hand-checkable: fix the visible error, halve the blind error, and confirm the
# blind metric moves by the full amount while pooled moves by blind_frac x it.
# This is the reason --select-on val_blind_mae exists.
g, valid, fxb = scene()
b = labels(occ_cols=tuple(range(2)))              # 2 of 8 columns -> 25% blind
err_vis, err_blind, err_blind_better = 1.0, 8.0, 4.0
blind_any = b.sum(dim=1, keepdim=True) > 0.5


def pred_with(e_vis, e_blind):
    # Perturb DEPTH by a fixed amount, then convert back to disparity, so the
    # metric's own fxb/z conversion cannot smear the intended error.
    depth_gt = FXB / g
    depth = torch.where(blind_any, depth_gt + e_blind, depth_gt + e_vis)
    return FXB / depth


p_a, p_b = pred_with(err_vis, err_blind), pred_with(err_vis, err_blind_better)
sa = strata_metrics(out_of(p_a), g, valid, b, fxb)
sb = strata_metrics(out_of(p_b), g, valid, b, fxb)
blind_delta = sa[0] / sa[1] - sb[0] / sb[1]
pooled_delta = ((sa[0] + sa[2]) / (sa[1] + sa[3])
                - (sb[0] + sb[2]) / (sb[1] + sb[3]))
frac = sa[1] / (sa[1] + sa[3])
check("blind metric reports the full improvement",
      close(blind_delta, err_blind - err_blind_better),
      f"{blind_delta:.4f} == {err_blind - err_blind_better}")
check("pooled metric dilutes it by exactly the blind fraction",
      close(pooled_delta, blind_delta * frac),
      f"{pooled_delta:.4f} == {blind_delta:.4f} x {frac:.3f}")
check("visible stratum unchanged between the two predictions",
      close(sa[2] / sa[3], sb[2] / sb[3]), f"{sa[2] / sa[3]:.4f}")

# -- 5. detection counts: perfect, inverted, and empty --------------------
g, valid, fxb = scene()
b = labels(occ_cols=(3, 4))
big = 10.0
occ_true = (b[:, 0:1] > 0.5)
logits_perfect = torch.where(occ_true, big, -big).expand(1, 2, H, W).clone()
sm_p = strata_metrics(out_of(g, logits_perfect), g, valid, b, fxb)
tp, fp, fn = sm_p[4], sm_p[5], sm_p[6]
check("perfect detection: fp == fn == 0", fp == 0 and fn == 0, f"tp={tp}")
check("perfect detection: tp == the occluded pixel count",
      tp == 2 * H, f"{tp} == {2 * H}")

logits_inv = -logits_perfect
sm_i = strata_metrics(out_of(g, logits_inv), g, valid, b, fxb)
check("inverted detection: tp == 0 and both error counts non-zero",
      sm_i[4] == 0 and sm_i[5] > 0 and sm_i[6] > 0,
      f"tp={sm_i[4]} fp={sm_i[5]} fn={sm_i[6]}")

sm_none = strata_metrics(out_of(g), g, valid, b, fxb)
check("no blind_logits -> detection counts stay 0",
      sm_none[4] == sm_none[5] == sm_none[6] == 0.0)

# -- 6. out_of_frame is excluded from the detection score -----------------
# It is computed from `x - d < 0` and fed to the module as an INPUT, so scoring
# it would report our own arithmetic back as a result. Changing only the
# out_of_frame labels must leave tp/fp/fn untouched.
b_more_oof = labels(occ_cols=(3, 4), oof_cols=(0, 1, 6, 7))
sm_oof = strata_metrics(out_of(g, logits_perfect), g, valid, b_more_oof, fxb)
check("detection counts ignore the out_of_frame channel",
      (sm_oof[4], sm_oof[5], sm_oof[6]) == (tp, fp, fn),
      f"{(sm_oof[4], sm_oof[5], sm_oof[6])} == {(tp, fp, fn)}")
check("but out_of_frame DOES count toward the blind stratum",
      sm_oof[1] == 6 * H, f"{sm_oof[1]} == {6 * H}")

# -- 7. labels outside `valid` cannot inflate the detection score ---------
g, valid, fxb = scene()
valid_half = valid.clone()
valid_half[:, :, :, 4:] = 0.0
b = labels(occ_cols=(3, 5))        # column 5 is invalid
sm_v = strata_metrics(out_of(g, logits_perfect), g, valid_half, b, fxb)
check("invalid pixels excluded from detection counts",
      sm_v[4] == H, f"tp={sm_v[4]} (only column 3 is valid) == {H}")
check("invalid pixels excluded from the blind stratum",
      sm_v[1] == H, f"{sm_v[1]} == {H}")

# -- 8. pixels beyond max_eval_depth are excluded from both strata --------
# depth = fxb/disp; disp 1 px -> 80 m, well past the 30 m cutoff.
g_far = torch.full((1, 1, H, W), 1.0)
valid_f = torch.ones_like(g_far)
b_far = labels(occ_cols=(0,))
sm_far = strata_metrics(out_of(g_far + 0.1), g_far, valid_f, b_far, fxb)
check("pixels past max_eval_depth leave both strata empty",
      sm_far[1] == 0 and sm_far[3] == 0, f"blind={sm_far[1]} vis={sm_far[3]}")

# --------------------------------------------------------------------------
# validate(): the aggregation must be sums-then-divide, not mean-of-ratios.
# The blind fraction varies 6.4x across this project's environments, so
# averaging per-batch ratios is a large and systematic error, not a rounding
# one. Two deliberately lopsided batches catch it.
# --------------------------------------------------------------------------
print()
print("validate() aggregation")


class StubModel(torch.nn.Module):
    """Returns a prediction already stored on the batch, so validate() can be
    driven with exactly chosen errors."""

    def __init__(self):
        super().__init__()
        self.cur = None

    def forward(self, left, right, fxb):
        return self.cur

    def eval(self):
        return self


def make_batch(n_blind_cols, e_vis, e_blind, logit_sign=1.0):
    g = torch.full((1, 1, 1, H, W), 8.0)
    valid = torch.ones_like(g)
    b = torch.zeros(1, 1, 2, H, W)
    for c in range(n_blind_cols):
        b[0, 0, 0, :, c] = 1.0
    blind_any = b[:, 0].sum(dim=1, keepdim=True) > 0.5
    depth_gt = FXB / g[:, 0]
    depth = torch.where(blind_any, depth_gt + e_blind, depth_gt + e_vis)
    pred = FXB / depth
    occ_true = b[0, 0, 0:1] > 0.5
    logits = torch.where(occ_true, 10.0 * logit_sign,
                         -10.0 * logit_sign).expand(1, 2, H, W).clone()
    return {"left": torch.zeros(1, 1, 3, H, W), "right": torch.zeros(1, 1, 3, H, W),
            "disp": g, "valid": valid, "blind_spot": b,
            "fxb": torch.tensor([FXB])}, pred, logits


class StubLoader:
    def __init__(self, items):
        self.items = items

    def __iter__(self):
        return iter(self.items)


model = StubModel()
args = types.SimpleNamespace(model="stub_fxb", pose_noise=0.0,
                             pose_noise_trans=0.0)


def criterion(out, gt, valid, blind=None):
    return torch.tensor(0.0)


# Batch A: 1 of 8 columns blind (12.5%), blind error 8 m.
# Batch B: 7 of 8 columns blind (87.5%), blind error 1 m.
# mean-of-ratios would give (8 + 1) / 2 = 4.5 m. The correct, count-weighted
# answer is (1*8*8 + 7*8*1) / (1*8 + 7*8) = 120/64 = 1.875 m.
ba, pa, la = make_batch(1, 0.0, 8.0)
bb, pb, lb = make_batch(7, 0.0, 1.0)


class SeqModel(StubModel):
    def __init__(self, preds):
        super().__init__()
        self.preds = list(preds)
        self.i = 0

    def forward(self, left, right, fxb):
        p, lg = self.preds[self.i]
        self.i += 1
        return {"disp": p, "blind_logits": lg}


m2 = SeqModel([(pa, la), (pb, lb)])
v = validate(m2, StubLoader([ba, bb]), args, "cpu", criterion)
expected = (1 * H * 8.0 + 7 * H * 1.0) / (1 * H + 7 * H)
check("blind MAE is count-weighted across batches, not a mean of ratios",
      close(v["blind_mae"], expected),
      f"{v['blind_mae']:.4f} == {expected:.4f} (mean-of-ratios would be 4.5)")
check("blind_frac is count-weighted too",
      close(v["blind_frac"], 8.0 / 16.0),
      f"{v['blind_frac']:.4f} == 0.5")
check("visible stratum is error-free in this construction",
      close(v["vis_mae"], 0.0), f"{v['vis_mae']:.6f}")
check("occ F1 == 1.0 for perfect per-batch detection",
      close(v["occ_f1"], 1.0), f"{v['occ_f1']:.4f}")

# -- the no-labels path: every blind key must be None, not 0.0 ------------
# "not measured" and "measured zero" are different statements, and the blind
# stratum legitimately reaches 0 under an oracle.
ba_nl = {k: v2 for k, v2 in ba.items() if k != "blind_spot"}
m3 = SeqModel([(pa, la)])
v_nl = validate(m3, StubLoader([ba_nl]), args, "cpu", criterion)
check("no labels -> blind keys are None, not 0.0",
      all(v_nl[k] is None for k in
          ("blind_mae", "vis_mae", "blind_frac", "occ_p", "occ_r", "occ_f1")),
      str({k: v_nl[k] for k in ("blind_mae", "occ_f1")}))
check("no labels -> pooled metrics still reported",
      v_nl["epe"] is not None and v_nl["mae"] is not None)


# --------------------------------------------------------------------------
# The log.csv readers must ignore the --eval-at-init baseline row. No
# checkpoint exists at epoch -1 and fit() never saves one there, so letting it
# into a min() would report a "best" that no best.pth holds - and for a
# frozen-base run that row is exactly the number every epoch must beat.
# A resumed run appends a fresh -1 row, so duplicates must be handled too.
# --------------------------------------------------------------------------
print()
print("log.csv readers vs the epoch -1 baseline row")

import tempfile  # noqa: E402

from train_tartanair import (_log_csv_epes, _log_csv_best_epoch,  # noqa: E402
                             _log_csv_total_seconds, _is_pretrain_row)

HDR = ("epoch,train_loss,val_epe,val_d1,val_depth_mae_30m,lr,seconds,"
       "val_blind_mae,val_vis_mae,val_blind_frac,val_occ_p,val_occ_r,"
       "val_occ_f1")
# Two identical baseline rows (a resume), then two trained epochs. The
# baseline's EPE (2.0637) and MAE (1.1951) are deliberately WORSE than the
# trained rows', and its blind MAE is the target the method must beat.
ROWS = [
    "-1,,2.0637,14.2331,1.1951,,80,2.6815,0.8343,0.1953,0.1648,1.0000,0.2829",
    "-1,,2.0637,14.2331,1.1951,,135,2.6815,0.8343,0.1953,0.1648,1.0000,0.2829",
    "0,0.4099,2.0100,14.0,1.1400,9.94e-04,465,2.5000,0.8343,0.1953,0.30,0.40,0.34",
    "1,0.3701,1.9900,13.9,1.1300,9.76e-04,612,2.4000,0.8343,0.1953,0.33,0.45,0.38",
]
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "log.csv")
    with open(p, "w") as f:
        f.write(HDR + "\n" + "\n".join(ROWS) + "\n")
    best, final, best_mae = _log_csv_epes(p)
    check("best val_epe skips the baseline row", best == "1.9900", best)
    check("best depth MAE skips the baseline row", best_mae == "1.1300", best_mae)
    check("final val_epe is the last TRAINED epoch", final == "1.9900", final)
    check("best epoch is never -1", _log_csv_best_epoch(p) == "1",
          _log_csv_best_epoch(p))
    # 465 + 612 = 1077; the two 80/135 s baseline passes must not be counted.
    check("total seconds excludes the baseline passes",
          close(_log_csv_total_seconds(p), 1077.0),
          f"{_log_csv_total_seconds(p)} == 1077.0")

    # A baseline-only log (a run killed before its first epoch, which is
    # exactly what happened at 13:09) must report nothing rather than report
    # the untrained score as a result.
    p2 = os.path.join(td, "init_only.csv")
    with open(p2, "w") as f:
        f.write(HDR + "\n" + ROWS[0] + "\n")
    check("a baseline-only log reports no best at all",
          _log_csv_epes(p2) == ("", "", "") and _log_csv_best_epoch(p2) == "",
          str(_log_csv_epes(p2)))

check("_is_pretrain_row tolerates a blank/garbage epoch field",
      _is_pretrain_row({"epoch": ""}) is False
      and _is_pretrain_row({"epoch": "x"}) is False
      and _is_pretrain_row({"epoch": "-1"}) is True
      and _is_pretrain_row({"epoch": "0"}) is False)

print()
print(f"{len(FAILS)} failure(s)" + ("" if not FAILS else ": " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
