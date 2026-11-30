"""The oracle/floor bracket: how much is blind-spot filling actually worth?

This is the experiment that decides whether a blind-spot method paper is worth
writing, and it runs entirely on checkpoints that already exist. It answers
three questions that no amount of architecture work can answer afterwards:

  1. DECOMPOSITION. The reported metric (depth MAE < 30 m) pools every valid
     pixel. Blind spots are ~9.7% of them, so an improvement confined to blind
     spots is diluted ~10x in the headline number. Splitting the metric into
     visible / occluded / out_of_frame says how large the dilution really is,
     and whether the temporal model's advantage lives where the mechanism says
     it should.

  2. THE ORACLE (ceiling). Substitute ground-truth disparity inside blind spots
     and re-measure the pooled metric. That is the entire prize available to
     any filling method, perfect or otherwise. If it is small, no method is
     worth building and this script has saved a month.

  3. THE FLOOR (baseline). Fill blind spots with the classic non-learned
     post-process - propagate the background disparity along the scanline - and
     re-measure. Whatever fraction of the oracle gap this captures is a
     contribution a reviewer will say requires no learning at all.

The paper lives in the space between 2 and 3. A fourth number falls out for
free and is arguably the most important of all: how the *unmodified* prediction
already scores inside blind spots. Cost-volume aggregation propagates from
visible to occluded regions whether or not anyone asked it to, so if the raw
prediction already beats the floor, the "filling" framing is weaker than it
looks and the honest contribution is detection plus calibrated uncertainty.

  4. DETECTION WITHOUT LEARNING. The labels come from a left-right consistency
     test that needs the right camera's GT depth, so it cannot run at
     inference. What can run is the forward-warp collision test on the
     *predicted* disparity, plus the exact out-of-frame rule. Scoring that
     against the labels gives the precision/recall a learned detection head
     has to beat. If it is already high, detection is a geometry
     post-process and only the filling half is a contribution.

Metric definitions are imported from train.metrics rather than reimplemented,
so every number here is the same quantity log.csv reports.

CAVEAT ON COMPARABILITY WITH log.csv. This script evaluates with augment=False
(centre crop, no photometric jitter). The training runs built their val_loader
from the same dataset object as the train_loader, which has augment=True, so
their logged val numbers were measured under random crops and colour jitter.
That is a defect in the training script, not here - but it means the pooled
number below will not reproduce log.csv exactly. Every comparison this script
makes is internal to a single pass, so the brackets are unaffected.

  python scripts/blind_spot_bracket.py --ckpt runs_v3/*/best.pth \
      --data ~/datasets/tartanair --max-windows 200 --out bracket.csv
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model                      # noqa: E402
from occlusion import geometric_occlusion           # noqa: E402
from stereo_datasets import TartanAirDataset        # noqa: E402
from train import metrics                           # noqa: E402
from train_tartanair import environment_split, subsample  # noqa: E402

# Mask names, in report order. "all" is what log.csv reports.
STRATA = ("all", "visible", "occluded", "out_of_frame", "blind")
# Prediction variants: raw, ceiling, and two non-learned floors.
VARIANTS = ("raw", "oracle", "floor_bg", "floor_near")


# ---------------------------------------------------------------------------
# Non-learned fills
# ---------------------------------------------------------------------------
def _scanline_neighbours(disp, src):
    """For each pixel, the nearest `src` value to its left and to its right.

    Returns (left_val, left_dist, right_val, right_dist) as float32/int arrays.
    Distance is +inf (as a large int) where no such neighbour exists on the row.
    Vectorised over (N, H, W) with a running max/min over the column index,
    which is the standard trick for "nearest set bit along an axis".
    """
    N, H, W = disp.shape
    cols = np.broadcast_to(np.arange(W), (N, H, W))

    li = np.where(src, cols, -1)
    li = np.maximum.accumulate(li, axis=2)            # nearest src at or left
    ri = np.where(src, cols, W)
    ri = np.minimum.accumulate(ri[:, :, ::-1], axis=2)[:, :, ::-1]

    big = W + 1
    l_dist = np.where(li >= 0, cols - li, big)
    r_dist = np.where(ri < W, ri - cols, big)
    l_val = np.take_along_axis(disp, np.clip(li, 0, W - 1), axis=2)
    r_val = np.take_along_axis(disp, np.clip(ri, 0, W - 1), axis=2)
    return l_val, l_dist, r_val, r_dist


def fill_blind(disp, blind, src, mode):
    """Overwrite `blind` pixels of `disp` by propagating along the scanline.

    `src` marks the pixels that may be copied from - visible and valid. The
    source values are the model's own predictions, so this is a realistic
    post-process rather than an oracle: it uses no information the model did
    not already have.

    mode "bg"   : the smaller (farther) of the two bracketing values. This is
                  the geometrically correct choice and the classic one. A
                  left-image occlusion is background revealed in one view and
                  hidden in the other, so the surface that actually occupies
                  those pixels is the farther of the two neighbours, i.e. the
                  one with lower disparity. Handedness-agnostic by taking the
                  min, so it does not depend on which camera is the reference.
    mode "near" : the nearest bracketing value, whichever side. A deliberately
                  naive control - it will drag foreground disparity into
                  occluded bands and should do worse than "bg". If it does not,
                  the labels are not marking what we think they are.
    """
    out = disp.copy()
    l_val, l_dist, r_val, r_dist = _scanline_neighbours(disp, src)
    have_l, have_r = l_dist <= disp.shape[2], r_dist <= disp.shape[2]

    if mode == "bg":
        both = np.minimum(l_val, r_val)
    elif mode == "near":
        both = np.where(l_dist <= r_dist, l_val, r_val)
    else:
        raise ValueError(mode)

    pick = np.where(have_l & have_r, both,
                    np.where(have_l, l_val, np.where(have_r, r_val, disp)))
    out[blind] = pick[blind]
    return out


# ---------------------------------------------------------------------------
# Zero-training detection baseline
# ---------------------------------------------------------------------------
def detect_from_prediction(pred, valid, tol=1.0):
    """Blind-spot detection using only what a deployed model actually has.

    The ground-truth labels come from a left-right consistency test, which
    needs the right camera's GT depth and so exists only at training time. At
    inference there is one disparity map, so the available test is the
    forward-warp z-buffer collision on the *predicted* disparity, plus the
    exact out-of-frame rule x - d < 0.

    This is the baseline any learned detection head has to beat, and it costs
    no training. If it already scores well, "blind-spot detection" is a
    geometry post-process and only the filling half of the paper is a
    contribution.

    Returns (pred_occluded, pred_out_of_frame) as bool (N, H, W).
    """
    N, H, W = pred.shape
    xs = np.broadcast_to(np.arange(W, dtype=np.float32), (H, W))
    occ = np.empty((N, H, W), dtype=bool)
    oof = np.empty((N, H, W), dtype=bool)
    for i in range(N):
        v = valid[i]
        oof[i] = v & (np.rint(xs - pred[i]) < 0)
        occ[i] = geometric_occlusion(pred[i], valid=v, tol=tol) & ~oof[i]
    return occ, oof


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else float("nan")
    return p, r, f


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_window(model, model_name, batch, device):
    """Yield (t, pred_disp) for every frame in the window, in order.

    Mirrors train.run_window's dispatch so the predictions are the same ones
    training scored, without dragging in the loss.

    The fxb-conditioned models are selected by their `_fxb` suffix rather than
    by an explicit name list. train.run_window hard-codes the list and
    evaluate.py hard-codes a *stale* copy of it - which is why evaluate.py
    cannot run pyr2d_casc2d_fxb at all, it raises a missing-argument TypeError.
    The suffix is the project's actual naming convention for "takes fxb", so
    keying on it means a new model needs no change here.
    """
    T = batch["left"].shape[1]
    if model_name in ("c3d_3dhg_10_fxb", "c3d_3dhg_3_fxb"):
        out = model(batch["left"], batch["right"], batch["fxb"])
        yield T - 1, out["disp"]
        return
    state = None
    for t in range(T):
        if model_name == "siam2d_egomotion_fxb":
            out = model(batch["left"][:, t], batch["right"][:, t], batch["K"],
                        batch["fxb"], state=state,
                        rel_pose=batch["rel_pose"][:, t])
            state = out["state"]
        elif model_name.endswith("_fxb"):
            out = model(batch["left"][:, t], batch["right"][:, t], batch["fxb"])
        else:
            out = model(batch["left"][:, t], batch["right"][:, t])
        yield t, out["disp"]


# ---------------------------------------------------------------------------
# Accumulation
# ---------------------------------------------------------------------------
class Acc:
    """Running (epe_sum, d1_sum, mae_sum, n_valid, n_depth) per key."""

    def __init__(self):
        self.d = {}

    def add(self, key, m):
        s = self.d.setdefault(key, [0.0] * 5)
        self.d[key] = [a + b for a, b in zip(s, m)]

    def epe(self, key):
        s = self.d.get(key)
        return s[0] / s[3] if s and s[3] else float("nan")

    def mae(self, key):
        s = self.d.get(key)
        return s[2] / s[4] if s and s[4] else float("nan")

    def n_valid(self, key):
        s = self.d.get(key)
        return int(s[3]) if s else 0

    def n_depth(self, key):
        s = self.d.get(key)
        return int(s[4]) if s else 0


def run_ckpt(ckpt_path, args, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ca = ck.get("args", {})
    if not isinstance(ca, dict):
        ca = vars(ca)

    model_name = ca.get("model")
    if not model_name:
        raise SystemExit(f"{ckpt_path}: checkpoint has no args['model']")
    window = ca.get("window") or 1
    max_disp = ca.get("max_disp", 128)
    crop = ca.get("crop", "480x640")
    crop = tuple(int(x) for x in crop.split("x")) if crop else None

    # Reproduce the run's own validation set. augment=False on purpose - see
    # the module docstring's comparability caveat.
    ds = TartanAirDataset(
        args.data, camera=ca.get("camera", "front"),
        difficulty=ca.get("difficulty"), envs=args.envs or ca.get("envs"),
        exclude_envs=[] if args.no_exclude else (ca.get("test_envs") or []),
        scale=ca.get("scale", 1.0), window=window,
        frame_stride=ca.get("frame_stride", 1), crop=crop,
        augment=False, max_disp=max_disp,
        blind_spots=True)

    if args.all_envs:
        # Every environment, not the run's val split: occlusion rate varies
        # 6.4x across environments, so a bracket measured on one environment
        # is not a bracket for the corpus.
        val_set = Subset(ds, list(range(len(ds))))
        split_name = "all-envs"
    else:
        _, val_set, held = environment_split(ds, ca.get("val_frac", 0.15),
                                             ca.get("val_envs"))
        if ca.get("data_fraction") is not None:
            n_val = ca.get("max_val_windows")
            if n_val is None:
                n_val = max(1, int(round(len(val_set) * ca["data_fraction"])))
            val_set = subsample(val_set, n_val, ca.get("seed", 42) + 1, "val")
        split_name = ",".join(held) if held else "by-sequence"

    if args.max_windows and len(val_set) > args.max_windows:
        # Evenly spaced, not the first N: windows are consecutive in time, so
        # the first N would be one corner of one trajectory.
        step = len(val_set) / args.max_windows
        idx = [int(i * step) for i in range(args.max_windows)]
        val_set = Subset(val_set, idx)

    loader = DataLoader(val_set, batch_size=args.bs, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = build_model(model_name, max_disp=max_disp,
                        yolo_scale=ca.get("yolo_scale", "n")).to(device).eval()
    model.load_state_dict(ck["model"])

    acc = Acc()
    px = {"valid": 0, "occluded": 0, "out_of_frame": 0}
    det = {f"{c}_{k}": 0 for c in ("occ", "oof", "any") for k in ("tp", "fp", "fn")}
    t0, n_frames = time.time(), 0

    for batch in loader:
        for k in batch:
            batch[k] = batch[k].to(device, non_blocking=True)
        for t, pred in predict_window(model, model_name, batch, device):
            gt = batch["disp"][:, t]
            valid = batch["valid"][:, t]
            bs = batch["blind_spot"][:, t]          # (B, 2, H, W)
            fxb = batch["fxb"]

            occ = bs[:, 0:1] > 0.5
            oof = bs[:, 1:2] > 0.5
            blind = occ | oof
            vis = ~blind

            px["valid"] += int((valid > 0.5).sum())
            px["occluded"] += int((occ & (valid > 0.5)).sum())
            px["out_of_frame"] += int((oof & (valid > 0.5)).sum())

            masks = {"all": valid,
                     "visible": valid * vis.float(),
                     "occluded": valid * occ.float(),
                     "out_of_frame": valid * oof.float(),
                     "blind": valid * blind.float()}

            # Non-learned fills are computed on the raw prediction, using only
            # visible+valid pixels as sources.
            pn = pred.detach().float().cpu().numpy()[:, 0]
            src = ((valid > 0.5) & vis).cpu().numpy()[:, 0]
            bl = ((valid > 0.5) & blind).cpu().numpy()[:, 0]
            variants = {
                "raw": pred,
                "oracle": torch.where(blind & (valid > 0.5), gt, pred),
                "floor_bg": torch.from_numpy(
                    fill_blind(pn, bl, src, "bg")).unsqueeze(1).to(pred.device),
                "floor_near": torch.from_numpy(
                    fill_blind(pn, bl, src, "near")).unsqueeze(1).to(pred.device),
            }

            # Zero-training detection, scored only over valid pixels.
            vn_np = (valid > 0.5).cpu().numpy()[:, 0]
            p_occ, p_oof = detect_from_prediction(pn, vn_np)
            g_occ = (occ & (valid > 0.5)).cpu().numpy()[:, 0]
            g_oof = (oof & (valid > 0.5)).cpu().numpy()[:, 0]
            for tag, pm, gm in (("occ", p_occ, g_occ), ("oof", p_oof, g_oof),
                                ("any", p_occ | p_oof, g_occ | g_oof)):
                det[f"{tag}_tp"] += int((pm & gm).sum())
                det[f"{tag}_fp"] += int((pm & ~gm).sum())
                det[f"{tag}_fn"] += int((~pm & gm).sum())

            for vname, p in variants.items():
                for mname, m in masks.items():
                    if vname != "raw" and mname in ("visible",):
                        continue    # fills never touch visible pixels
                    acc.add((vname, mname), metrics(p, gt, m, fxb))
            n_frames += pred.shape[0]

    dt = time.time() - t0
    return dict(acc=acc, px=px, det=det, model=model_name, split=split_name,
                n_windows=len(val_set), n_frames=n_frames, seconds=dt,
                seed=ca.get("seed", ""), data_fraction=ca.get("data_fraction", ""),
                epochs=ca.get("epochs", ""), ck_epoch=ck.get("epoch", ""))


def report(name, r):
    acc, px = r["acc"], r["px"]
    v = max(px["valid"], 1)
    print(f"\n=== {name} ({r['model']}, seed {r['seed']}, "
          f"val={r['split']}, {r['n_frames']} frames, {r['seconds']:.0f}s) ===")
    print(f"  blind-spot coverage of valid pixels: "
          f"occluded {100 * px['occluded'] / v:.2f}%  "
          f"out_of_frame {100 * px['out_of_frame'] / v:.2f}%  "
          f"union {100 * (px['occluded'] + px['out_of_frame']) / v:.2f}%")

    print("\n  (1) DECOMPOSITION of the raw prediction")
    print(f"      {'stratum':<14} {'depth MAE<30m':>14} {'EPE px':>9} {'pixels<30m':>12}")
    nd_all = max(acc.n_depth(("raw", "all")), 1)
    for s in STRATA:
        k = ("raw", s)
        print(f"      {s:<14} {acc.mae(k):>14.4f} {acc.epe(k):>9.4f} "
              f"{100 * acc.n_depth(k) / nd_all:>11.2f}%")

    base = acc.mae(("raw", "all"))
    orc = acc.mae(("oracle", "all"))
    print("\n  (2) BRACKET on the pooled metric (depth MAE<30m, lower better)")
    print(f"      raw                      {base:.4f}")
    for vn, label in (("floor_bg", "floor: background fill"),
                      ("floor_near", "floor: nearest fill"),
                      ("oracle", "oracle: GT in blind spots")):
        m = acc.mae((vn, "all"))
        gain = base - m
        frac = 100 * gain / (base - orc) if abs(base - orc) > 1e-9 else float("nan")
        print(f"      {label:<24} {m:.4f}   ({gain:+.4f}, "
              f"{frac:.1f}% of the oracle gap)")
    print(f"      --> the entire prize is {base - orc:.4f} m "
          f"({100 * (base - orc) / base:.1f}% of the reported metric)")

    print("\n  (3) INSIDE blind spots only (depth MAE<30m)")
    for vn in ("raw", "floor_bg", "floor_near"):
        print(f"      {vn:<24} {acc.mae((vn, 'blind')):.4f}")
    print("      ^ if raw already beats the floors, aggregation is "
          "filling them unasked")

    d = r["det"]
    print("\n  (4) DETECTION with no learning (forward-warp test on the "
          "predicted disparity)")
    print(f"      {'channel':<14} {'precision':>10} {'recall':>9} {'F1':>7}")
    for tag, label in (("occ", "occluded"), ("oof", "out_of_frame"),
                       ("any", "union")):
        p, rc, f1 = prf(d[f"{tag}_tp"], d[f"{tag}_fp"], d[f"{tag}_fn"])
        print(f"      {label:<14} {p:>10.3f} {rc:>9.3f} {f1:>7.3f}")
    print("      ^ what a learned detection head must beat to be worth having")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/datasets/tartanair"))
    ap.add_argument("--envs", nargs="+", default=None,
                    help="override the environments to load (default: the "
                         "ones the checkpoint was trained with)")
    ap.add_argument("--no-exclude", action="store_true",
                    help="ignore the run's --test-envs exclusion. Needed to "
                         "evaluate ON the held-out test environment, which is "
                         "the cleanest out-of-domain data available: "
                         "--envs Ocean --all-envs --no-exclude")
    ap.add_argument("--all-envs", action="store_true",
                    help="evaluate on every environment instead of the run's "
                         "validation split")
    ap.add_argument("--max-windows", type=int, default=200,
                    help="cap, sampled evenly across the split (0 = no cap)")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None, help="write a CSV summary here")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for ckpt in args.ckpt:
        name = os.path.basename(os.path.dirname(ckpt))
        try:
            r = run_ckpt(ckpt, args, device)
        except Exception as e:                                # noqa: BLE001
            print(f"\n=== {name}: FAILED: {type(e).__name__}: {e}")
            continue
        report(name, r)
        acc = r["acc"]
        row = dict(run=name, model=r["model"], seed=r["seed"],
                   split=r["split"], n_frames=r["n_frames"],
                   occ_pct=100 * r["px"]["occluded"] / max(r["px"]["valid"], 1),
                   oof_pct=100 * r["px"]["out_of_frame"] / max(r["px"]["valid"], 1))
        for tag in ("occ", "oof", "any"):
            p, rc, f1 = prf(r["det"][f"{tag}_tp"], r["det"][f"{tag}_fp"],
                            r["det"][f"{tag}_fn"])
            row[f"det_{tag}_p"] = f"{p:.4f}"
            row[f"det_{tag}_r"] = f"{rc:.4f}"
            row[f"det_{tag}_f1"] = f"{f1:.4f}"
        for vn in VARIANTS:
            for s in STRATA:
                if vn != "raw" and s == "visible":
                    continue
                row[f"{vn}_{s}_mae"] = f"{acc.mae((vn, s)):.4f}"
                row[f"{vn}_{s}_epe"] = f"{acc.epe((vn, s)):.4f}"
        rows.append(row)

    if args.out and rows:
        keys = list(rows[0].keys())
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
