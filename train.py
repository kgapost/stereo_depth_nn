"""Train the siam2d_3dhg (FastStereoNet) or siam2d_egomotion_fxb (TempoBandNet) model.

Examples:
  # siam2d_3dhg, single frames
  python train.py --model siam2d_3dhg --data ~/datasets/airsim_stereo --out runs/siam2d_3dhg

  # siam2d_egomotion_fxb, windows of 4 frames with ego-motion
  python train.py --model siam2d_egomotion_fxb --window 4 --bs 4 --data ~/datasets/airsim_stereo \
      --out runs/siam2d_egomotion_fxb --pose-noise 0.3

  # log-space objective aimed at the depth metrics rather than disparity EPE
  python train.py --model yolo2d_3dhg --loss logl1 --data ~/datasets/airsim_stereo \
      --out runs/yolo2d_3dhg_logl1

Validation is held out by *sequence* (never by frame) to avoid leakage.

The training objective is selected with --loss; see losses.py for what each
option optimises and why. Metrics are unaffected by the choice, so runs using
different losses stay directly comparable on val EPE / D1 / depth MAE.
"""

import argparse
import csv
import math
import os
import time
import traceback
from datetime import datetime

import torch
from torch.utils.data import DataLoader, Subset

from stereo_datasets import build_dataset
from losses import add_loss_args, build_loss
from models import build_model, count_parameters


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_duration(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _run_log_path(args):
    """Path to this run's plaintext log: one <run-name>.txt per experiment,
    collected in args.log_dir so a whole grid search is browsable in one
    folder instead of digging through each run's own --out directory."""
    log_dir = getattr(args, "log_dir", None) or "logs"
    os.makedirs(log_dir, exist_ok=True)
    run_name = os.path.basename(os.path.normpath(args.out))
    return os.path.join(log_dir, f"{run_name}.txt")


def log_exception(args):
    """Best-effort: append a timestamped traceback to this run's text log.

    Called from the outer try/except in main() so crashes that happen before
    fit() ever opens its log file (bad data path, OOM building the model,
    ...) still land somewhere instead of only flashing past on the console.
    """
    try:
        with open(_run_log_path(args), "a") as f:
            f.write(f"[{_now()}] FAILED\n")
            f.write(traceback.format_exc() + "\n")
    except Exception:
        pass  # logging the failure must never mask the original exception


def sequence_split(dataset, val_frac):
    """Split window indices by sequence id: last sequences go to validation."""
    n_seq = len(dataset.sequences)
    n_val = max(1, math.ceil(val_frac * n_seq)) if n_seq > 1 else 0
    val_sids = set(range(n_seq - n_val, n_seq))
    tr, va = [], []
    for pos, (sid, _) in enumerate(dataset.index):
        (va if sid in val_sids else tr).append(pos)
    return Subset(dataset, tr), Subset(dataset, va)


def perturb_poses(rel_pose, rot_std_deg, trans_std_frac):
    """Simulate VIO noise: small random rotation + proportional translation noise."""
    B = rel_pose.shape[0]
    dev = rel_pose.device
    w = torch.randn(B, 3, device=dev) * math.radians(rot_std_deg)
    theta = w.norm(dim=1, keepdim=True).clamp(min=1e-8)
    k = (w / theta).view(B, 3)
    K = torch.zeros(B, 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    I = torch.eye(3, device=dev).expand(B, 3, 3)
    s, c = torch.sin(theta).view(B, 1, 1), torch.cos(theta).view(B, 1, 1)
    dR = I + s * K + (1 - c) * (K @ K)
    out = rel_pose.clone()
    out[:, :3, :3] = dR @ rel_pose[:, :3, :3]
    t = rel_pose[:, :3, 3]
    out[:, :3, 3] = t + torch.randn_like(t) * (t.norm(dim=1, keepdim=True) * trans_std_frac + 1e-3)
    return out


def criterion_from_args(args):
    """Build the --loss criterion, defaulting to the original smooth-L1 so a
    caller that predates the flag (or an older args namespace restored from a
    checkpoint) keeps the previous behaviour exactly."""
    return build_loss(getattr(args, "loss", "smoothl1"),
                      w_log=getattr(args, "loss_w_log", 1.0),
                      w_grad=getattr(args, "loss_w_grad", 0.5),
                      silog_lambda=getattr(args, "loss_silog_lambda", 1.0),
                      w_det=getattr(args, "loss_w_det", 1.0),
                      w_blind=getattr(args, "loss_w_blind", 0.0),
                      det_pos_weight=getattr(args, "loss_det_pos_weight", 5.0))


@torch.no_grad()
def metrics(pred, gt, valid, fxb, max_eval_depth=30.0):
    """Returns (epe_sum, d1_sum, mae_depth_sum, n_valid, n_depth) for aggregation."""
    vb = valid > 0.5
    err = (pred - gt).abs()
    epe = err[vb].sum()
    d1 = ((err > 3.0) & (err > 0.05 * gt) & vb).sum().float()
    depth_gt = fxb.view(-1, 1, 1, 1) / gt.clamp(min=1e-3)
    depth_pred = fxb.view(-1, 1, 1, 1) / pred.clamp(min=1e-3)
    db = vb & (depth_gt < max_eval_depth)
    mae = (depth_pred - depth_gt).abs()[db].sum()
    return epe.item(), d1.item(), mae.item(), vb.sum().item(), db.sum().item()


# The blind metric. Kept as a separate function from metrics() above rather
# than folded into it, because metrics() is imported and called directly by
# scripts/blind_spot_bracket.py and by evaluate.py's accumulator, and its
# 5-tuple is unpacked positionally in both. Extending it would have been a
# silent-breakage change of exactly the kind this repo keeps paying for.
STRATA_FIELDS = ("mae_blind", "n_blind", "mae_vis", "n_vis", "tp", "fp", "fn")


@torch.no_grad()
def strata_metrics(out, gt, valid, blind, fxb, max_eval_depth=30.0):
    """Depth error split by stratum, plus occlusion-detection counts.

    WHY THIS EXISTS. The pooled depth MAE that log.csv has always reported
    cannot answer whether a blind-spot method worked. Blind spots are ~20% of
    valid pixels but 37.9-44.2% of that pooled number
    (scripts/blind_spot_bracket.py, 7 checkpoints), so an improvement confined
    to them arrives in the headline diluted ~5x - well inside the seed noise
    the pooled metric already carries. Selecting or reporting on the pooled
    number would hide the entire effect the method is built to produce.

    Returns SUMS AND COUNTS, never ratios. Averaging per-batch ratios would
    weight every batch equally regardless of how many blind pixels it held,
    and the blind fraction varies 6.4x across environments, so that error
    would be both large and systematic. The caller divides once at the end.

      mae_blind / n_blind   depth MAE inside blind spots, <max_eval_depth.
                            THE number the method has to move.
      mae_vis   / n_vis     depth MAE outside them. A GUARD, not a target:
                            the gated residual cannot change a visible pixel
                            by construction, so if this moves at all there is
                            a bug in the gate, not a trade-off to discuss.
      tp / fp / fn          occlusion-detection counts at logit > 0, for the
                            OCCLUDED channel only. out_of_frame is excluded
                            on purpose: it is computed from `x - d < 0` and
                            fed to the module as an input, so scoring it would
                            report the arithmetic back to us (F1 0.92 from the
                            rule alone). Occluded is the channel the
                            forward-warp test only reaches F1 0.18-0.37 on,
                            and so the only one that can show learning.
    """
    vb = valid > 0.5
    depth_gt = fxb.view(-1, 1, 1, 1) / gt.clamp(min=1e-3)
    depth_pred = fxb.view(-1, 1, 1, 1) / out["disp"].clamp(min=1e-3)
    err = (depth_pred - depth_gt).abs()

    db = vb & (depth_gt < max_eval_depth)
    # The labels are already a subset of `valid` (they are ANDed with it when
    # generated), so this is a partition of db, not an intersection of
    # independent masks.
    blind_any = blind.sum(dim=1, keepdim=True) > 0.5
    bb = db & blind_any
    nb = db & ~blind_any

    tp = fp = fn = 0.0
    logits = out.get("blind_logits")
    if logits is not None:
        pred_occ = (logits[:, 0:1] > 0) & vb
        true_occ = (blind[:, 0:1] > 0.5) & vb
        tp = (pred_occ & true_occ).sum().item()
        fp = (pred_occ & ~true_occ).sum().item()
        fn = (~pred_occ & true_occ).sum().item()

    return (err[bb].sum().item(), bb.sum().item(),
            err[nb].sum().item(), nb.sum().item(), tp, fp, fn)


def run_window(model, args, batch, device, train=True, criterion=None):
    """Run one (B,T,...) window; returns (loss, metrics, strata) of the final frame.

    `criterion` is the --loss function from losses.build_loss; built on demand
    when a caller does not supply one.

    `strata` is train.strata_metrics' tuple, or None when the batch carries no
    blind-spot labels (i.e. the run was launched without --blind-spots). It is
    None rather than zeros so a caller cannot mistake "not measured" for
    "measured zero" - the blind stratum legitimately reaches 0 under the
    oracle, so zeros are a meaningful value here.
    """
    if criterion is None:
        criterion = criterion_from_args(args)
    for k in batch:
        batch[k] = batch[k].to(device, non_blocking=True)
    T = batch["left"].shape[1]

    if args.model in ("c3d_3dhg_10_fxb", "c3d_3dhg_3_fxb"):
        # One forward call over the whole stacked window, not a per-frame
        # loop: the model consumes all T frames at once and predicts a
        # single disparity map for the last (current) one.
        out = model(batch["left"], batch["right"], batch["fxb"])
        gt, valid = batch["disp"][:, -1], batch["valid"][:, -1]
        bs_t = batch["blind_spot"][:, -1] if "blind_spot" in batch else None
        loss = criterion(out, gt, valid, blind=bs_t)
        m = metrics(out["disp"], gt, valid, batch["fxb"])
        sm = (None if bs_t is None else
              strata_metrics(out, gt, valid, bs_t, batch["fxb"]))
        return loss, m, sm

    state, loss, m, sm = None, 0.0, None, None
    for t in range(T):
        left, right = batch["left"][:, t], batch["right"][:, t]
        if args.model == "siam2d_egomotion_fxb":
            rel = batch["rel_pose"][:, t]
            if train and args.pose_noise > 0 and t > 0:
                rel = perturb_poses(rel, args.pose_noise, args.pose_noise_trans)
            out = model(left, right, batch["K"], batch["fxb"],
                        state=state, rel_pose=rel)
            state = out["state"]
        elif args.model.endswith("_fxb"):
            # Keyed on the suffix, not a name list. The list this replaces had
            # to be edited for every new fxb model and was duplicated in
            # evaluate.py, where the copy went stale and made pyr2d_casc2d_fxb
            # unrunnable (a missing-argument TypeError). "_fxb" is the
            # project's actual convention for "forward takes fxb", and the two
            # models that take more than fxb are handled above this branch.
            out = model(left, right, batch["fxb"])
        else:
            out = model(left, right)
        bs_t = batch["blind_spot"][:, t] if "blind_spot" in batch else None
        gt_t, valid_t = batch["disp"][:, t], batch["valid"][:, t]
        loss = loss + criterion(out, gt_t, valid_t, blind=bs_t)
        m = metrics(out["disp"], gt_t, valid_t, batch["fxb"])
        sm = (None if bs_t is None else
              strata_metrics(out, gt_t, valid_t, bs_t, batch["fxb"]))
    return loss / T, m, sm


@torch.no_grad()
def validate(model, val_loader, args, device, criterion):
    """One full validation pass; returns a dict of ratios, or None keys where
    the quantity was not measured.

    Split out of fit()'s loop so that --eval-at-init can run the identical
    pass before training starts. That matters more than code tidiness: with
    --freeze-base and the module's zero-initialised fill conv, an untrained
    blind-spot module reproduces its backbone EXACTLY, so this pass at epoch
    -1 is the backbone's own score on the very same windows, sampling, crop
    and seed as every later epoch. It replaces comparing against a number
    measured elsewhere (the bracket's 2.6455 m came from a different val
    subset) with a matched control measured here.
    """
    model.eval()
    sums = [0.0] * 5
    ssums = [0.0] * len(STRATA_FIELDS)
    had_strata = False
    for batch in val_loader:
        _, m, sm = run_window(model, args, batch, device, train=False,
                              criterion=criterion)
        sums = [a + b for a, b in zip(sums, m)]
        if sm is not None:
            had_strata = True
            ssums = [a + b for a, b in zip(ssums, sm)]

    r = {"epe": sums[0] / max(sums[3], 1),
         "d1": 100.0 * sums[1] / max(sums[3], 1),
         "mae": sums[2] / max(sums[4], 1),
         "blind_mae": None, "vis_mae": None, "blind_frac": None,
         "occ_p": None, "occ_r": None, "occ_f1": None}
    if not had_strata:
        return r

    mae_b, n_b, mae_v, n_v, tp, fp, fn = ssums
    # Guard against a val split with no blind pixels at all rather than
    # reporting 0.0, which would read as a perfect score.
    r["blind_mae"] = mae_b / n_b if n_b else None
    r["vis_mae"] = mae_v / n_v if n_v else None
    r["blind_frac"] = n_b / (n_b + n_v) if (n_b + n_v) else None
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    r["occ_p"], r["occ_r"] = p, rec
    r["occ_f1"] = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    return r


# Which validation quantity picks best.pth. "epe" is the historical default and
# stays the default: it is the only one every model can report, and changing it
# silently would make best.pth mean different things in different rounds.
SELECT_CHOICES = ("val_epe", "val_depth_mae_30m", "val_blind_mae")
_SELECT_KEY = {"val_epe": "epe", "val_depth_mae_30m": "mae",
               "val_blind_mae": "blind_mae"}


def fit(model, train_loader, val_loader, args, device):
    """Optimise `model`, logging to args.out/log.csv and saving last/best.pth.

    Split out of main() so train_tartanair.py trains under exactly the same
    schedule, loss and checkpoint format - only the data differs.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=args.amp)
    criterion = criterion_from_args(args)

    start_epoch, best_epe = 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best_epe = ck["epoch"] + 1, ck.get("best_epe", best_epe)
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    select_on = getattr(args, "select_on", "val_epe")
    sel_key = _SELECT_KEY[select_on]

    log_path = os.path.join(args.out, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            # The blind columns are appended AFTER the historical seven, and
            # every reader in this repo goes through csv.DictReader, so a
            # Round 3 log and a Round 4 log can both be read by the same code.
            # They are written blank for a run without --blind-spots.
            csv.writer(f).writerow(["epoch", "train_loss", "val_epe", "val_d1",
                                    "val_depth_mae_30m", "lr", "seconds",
                                    "val_blind_mae", "val_vis_mae",
                                    "val_blind_frac", "val_occ_p",
                                    "val_occ_r", "val_occ_f1"])

    def log_row(epoch, train_loss, v, lr, dt):
        with open(log_path, "a", newline="") as f:
            def g(k, fmt="{:.4f}"):
                x = None if v is None else v.get(k)
                return "" if x is None else fmt.format(x)
            csv.writer(f).writerow([
                epoch, "" if train_loss is None else f"{train_loss:.4f}",
                g("epe"), g("d1"), g("mae"),
                "" if lr is None else f"{lr:.2e}", f"{dt:.0f}",
                g("blind_mae"), g("vis_mae"), g("blind_frac"),
                g("occ_p"), g("occ_r"), g("occ_f1")])

    run_name = os.path.basename(os.path.normpath(args.out))
    txt = open(_run_log_path(args), "a")

    def tlog(msg):
        print(msg)
        txt.write(msg + "\n")
        txt.flush()

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=args.out)
    except Exception as e:
        tlog(f"[{_now()}] tensorboard unavailable ({e}); continuing without it")

    tlog("=" * 88)
    tlog(f"[{_now()}] {'resuming' if args.resume else 'starting'} run '{run_name}'  "
         f"model={args.model} bs={args.bs} lr={args.lr} epochs={args.epochs} "
         f"window={args.window} loss={getattr(args, 'loss', 'smoothl1')}")
    tlog(f"  data={args.data}  out={args.out}")

    print_every = max(1, getattr(args, "print_every", 10))
    eval_every = max(1, getattr(args, "eval_every", 1))
    patience = getattr(args, "patience", 0) or 0
    evals_since_best = 0
    tlog(f"  best.pth selected on {select_on}")

    # The matched baseline. Logged as epoch -1 so it sits in the same log.csv,
    # in the same units, measured on the same windows as every trained epoch.
    if getattr(args, "eval_at_init", False) and not args.resume:
        t_init = time.time()
        v0 = validate(model, val_loader, args, device, criterion)
        log_row(-1, None, v0, None, time.time() - t_init)
        tlog(f"[{_now()}] epoch -1 (UNTRAINED, matched baseline): "
             f"val EPE={v0['epe']:.3f}px depthMAE<30m={v0['mae']:.4f}m"
             + ("" if v0["blind_mae"] is None else
                f"  blind={v0['blind_mae']:.4f}m vis={v0['vis_mae']:.4f}m "
                f"(blind {100 * v0['blind_frac']:.1f}% of <30m pixels) "
                f"occF1={v0['occ_f1']:.3f}"))
        if getattr(args, "freeze_base", False):
            tlog("  this row IS the frozen backbone's own score: the module's "
                 "fill conv is zero-initialised, so an untrained module "
                 "reproduces its backbone exactly. Every later row is "
                 "comparable to it without any cross-run assumption.")

    try:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            t0, running = time.time(), 0.0
            n_steps = len(train_loader)
            for step, batch in enumerate(train_loader):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.split(":")[0], enabled=args.amp):
                    loss, m, _ = run_window(model, args, batch, device, train=True,
                                            criterion=criterion)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                running += loss.item()
                if (step + 1) % print_every == 0 or step + 1 == n_steps:
                    epe = m[0] / max(m[3], 1)
                    elapsed = time.time() - t0
                    avg = elapsed / (step + 1)
                    remaining = (n_steps - step - 1) + (args.epochs - epoch - 1) * n_steps
                    eta = avg * remaining
                    pct = 100.0 * (step + 1) / n_steps
                    print(f"\r  e{epoch} batch {step + 1}/{n_steps} ({pct:5.1f}%) "
                          f"loss={loss.item():.3f} epe(last)={epe:.2f}px "
                          f"| elapsed {_fmt_duration(elapsed)} eta {_fmt_duration(eta)}   ",
                          end="", flush=True)
            print()  # end the overwritten progress line before the epoch summary
            train_loss = running / max(n_steps, 1)

            do_eval = (epoch + 1) % eval_every == 0 or epoch == args.epochs - 1
            v = None
            val_epe = val_d1 = val_mae = None
            sel_value = None
            is_best = False
            if do_eval:
                v = validate(model, val_loader, args, device, criterion)
                val_epe, val_d1, val_mae = v["epe"], v["d1"], v["mae"]
                sel_value = v[sel_key]
                if sel_value is None:
                    raise SystemExit(
                        f"--select-on {select_on} but that quantity was not "
                        f"measured. A blind-spot selection needs --blind-spots "
                        f"(so the val batches carry labels) and a val split "
                        f"that actually contains blind pixels. Refusing to "
                        f"fall back to val_epe silently: best.pth would then "
                        f"mean something other than what was asked for.")
                is_best = sel_value < best_epe
            sched.step()
            dt = time.time() - t0

            if do_eval:
                extra = ""
                if v["blind_mae"] is not None:
                    extra = (f" | blind={v['blind_mae']:.4f}m "
                             f"vis={v['vis_mae']:.4f}m occF1={v['occ_f1']:.3f}")
                tlog(f"[{_now()}] epoch {epoch}: loss={train_loss:.3f}  "
                     f"val EPE={val_epe:.2f}px D1={val_d1:.2f}% "
                     f"depthMAE<30m={val_mae:.4f}m{extra}  ({dt:.0f}s)"
                     + ("  *new best*" if is_best else ""))
            else:
                tlog(f"[{_now()}] epoch {epoch}: loss={train_loss:.3f}  "
                     f"(no eval this epoch, next at epoch "
                     f"{min(epoch + eval_every - (epoch + 1) % eval_every, args.epochs - 1)}"
                     f")  ({dt:.0f}s)")
            log_row(epoch, train_loss, v, sched.get_last_lr()[0], dt)
            if tb is not None:
                tb.add_scalar("train/loss", train_loss, epoch)
                if do_eval:
                    tb.add_scalar("val/epe_px", val_epe, epoch)
                    tb.add_scalar("val/d1_pct", val_d1, epoch)
                    tb.add_scalar("val/depth_mae_30m", val_mae, epoch)
                    for k, tag in (("blind_mae", "val/blind_depth_mae_30m"),
                                   ("vis_mae", "val/visible_depth_mae_30m"),
                                   ("blind_frac", "val/blind_pixel_frac"),
                                   ("occ_p", "val/occ_precision"),
                                   ("occ_r", "val/occ_recall"),
                                   ("occ_f1", "val/occ_f1")):
                        if v[k] is not None:
                            tb.add_scalar(tag, v[k], epoch)
                tb.add_scalar("lr", sched.get_last_lr()[0], epoch)
                tb.add_scalar("epoch_seconds", dt, epoch)
                tb.flush()

            ck = {"model": model.state_dict(), "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "epoch": epoch,
                  # Keeps the "best_epe" key name whatever --select-on is, so
                  # every existing checkpoint reader keeps working. "select_on"
                  # beside it records what the number actually is, because a
                  # value under this key is no longer necessarily an EPE.
                  "best_epe": min(best_epe, sel_value) if do_eval else best_epe,
                  "select_on": select_on,
                  "args": vars(args)}
            torch.save(ck, os.path.join(args.out, "last.pth"))
            if is_best:
                prev_best = best_epe
                best_epe = sel_value
                torch.save(ck, os.path.join(args.out, "best.pth"))
                tlog(f"  >>> NEW BEST MODEL: {select_on} {sel_value:.4f} "
                     f"(previous best {prev_best:.4f}) - saved to best.pth <<<"
                     if prev_best != float("inf") else
                     f"  >>> NEW BEST MODEL: {select_on} {sel_value:.4f}"
                     f" - saved to best.pth <<<")

            # Early stopping. Counted in *evaluations* rather than epochs, so
            # --patience means the same thing regardless of --eval-every.
            if do_eval and patience:
                evals_since_best = 0 if is_best else evals_since_best + 1
                if evals_since_best >= patience:
                    tlog(f"[{_now()}] early stop: {evals_since_best} evaluations "
                         f"({evals_since_best * eval_every} epochs) with no "
                         f"improvement on {select_on} {best_epe:.4f} "
                         f"(--patience {patience})")
                    break
        tlog(f"[{_now()}] finished run '{run_name}': "
             f"best {select_on} {best_epe:.4f}")
    finally:
        if tb is not None:
            tb.close()
        txt.close()
    return best_epe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--dataset", default="airsim", choices=["airsim", "tartanair"])
    ap.add_argument("--camera", default=None,
                    help="--dataset airsim: which recorded right camera/baseline "
                         "to use, by AirSim camera name (e.g. Camera2) or image "
                         "folder (e.g. right_0060mm) - default: the first one in "
                         "calib.json's stereo_pairs (README Section 2.8). "
                         "--dataset tartanair: which of the six camera rigs "
                         "(default front, see TartanAirDataset)")
    ap.add_argument("--model", default="siam2d_3dhg",
                    choices=["siam2d_3dhg", "siam2d_2dun_fxb", "c3d_3dhg_10_fxb",
                            "c3d_3dhg_3_fxb", "siam2d_egomotion_fxb", "mobile2d_3dhg",
                            "pyr2d_casc2d", "yolo2d_3dhg"])
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--window", type=int, default=None,
                    help="temporal window (default: 1 siam2d_3dhg, "
                         "4 siam2d_egomotion_fxb)")
    ap.add_argument("--frame-stride", type=int, default=2,
                    help="gap between window frames (2 @10FPS => 0.2s of motion)")
    ap.add_argument("--crop", default=None,
                    help="HxW random crop (multiple of 16; 32 for --model yolo2d_3dhg)")
    ap.add_argument("--max-disp", type=int, default=128)
    add_loss_args(ap)
    ap.add_argument("--yolo-scale", default="n", choices=["n", "s", "m", "l", "x"],
                    help="YOLO26 compound scale for --model yolo2d_3dhg")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--select-on", default="val_epe", choices=list(SELECT_CHOICES),
                    help="which validation quantity picks best.pth. Default "
                         "val_epe, unchanged. val_blind_mae needs "
                         "--blind-spots and is the right choice for a "
                         "blind-spot run: the pooled metrics dilute the blind "
                         "stratum ~5x, so selecting on them picks a checkpoint "
                         "for a quantity the method is not trying to move.")
    ap.add_argument("--eval-at-init", action="store_true",
                    help="run one validation pass BEFORE training and log it "
                         "as epoch -1. With --freeze-base this row is the "
                         "backbone's own score on the identical val windows, "
                         "i.e. a matched baseline, because a zero-initialised "
                         "fill conv makes an untrained module reproduce its "
                         "backbone exactly.")
    ap.add_argument("--val-augment", default="off", choices=["on", "off"],
                    help="'off' leaves validation un-augmented, which is the "
                         "correct behaviour and now the default; 'on' is the "
                         "historical defect, kept only so a pre-Round-4 run "
                         "can be resumed on the metric it was scored with. "
                         "See train_tartanair.py's copy of this flag.")
    ap.add_argument("--pose-noise", type=float, default=0.0,
                    help="train-time rotation noise on rel poses, deg "
                         "(siam2d_egomotion_fxb)")
    ap.add_argument("--pose-noise-trans", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", default=None,
                    help="continue a run: restores weights, optimiser and epoch")
    ap.add_argument("--init", default=None,
                    help="warm-start weights only, e.g. from a TartanAir run")
    ap.add_argument("--log-dir", default="logs",
                    help="folder collecting one <run-name>.txt per experiment")
    ap.add_argument("--print-every", type=int, default=10,
                    help="update the same console line every N batches with "
                         "progress and an ETA")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: give up after N consecutive "
                         "evaluations with no improvement in val EPE (0 = "
                         "never stop early). Counted in evaluations, not "
                         "epochs, so it means the same thing at any "
                         "--eval-every.")
    ap.add_argument("--eval-every", type=int, default=4,
                    help="run validation every N epochs. The final epoch is "
                         "always evaluated regardless, so a run never ends "
                         "without a result. Note --patience counts "
                         "evaluations, not epochs, so raising this stretches "
                         "how long early stopping waits in wall-clock terms.")
    args = ap.parse_args()

    if args.window is None:
        args.window = {"siam2d_egomotion_fxb": 4, "c3d_3dhg_10_fxb": 10,
                       "c3d_3dhg_3_fxb": 3}.get(args.model, 1)
    crop = tuple(int(x) for x in args.crop.split("x")) if args.crop else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    try:
        dataset_kw = dict(window=args.window, frame_stride=args.frame_stride,
                          crop=crop, augment=True, max_disp=args.max_disp)
        if args.camera is not None:
            dataset_kw["camera"] = args.camera
        dataset = build_dataset(args.dataset, args.data, **dataset_kw)
        # Same un-augmented validation view as train_tartanair.py; see
        # stereo_datasets.eval_view and --val-augment there for why.
        val_source = (dataset if getattr(args, "val_augment", "off") == "on"
                      else dataset.eval_view())
        train_set, _ = sequence_split(dataset, args.val_frac)
        _, val_set = sequence_split(val_source, args.val_frac)
        print(f"{len(dataset.sequences)} sequences -> {len(train_set)} train / "
              f"{len(val_set)} val windows (window={args.window})")

        train_loader = DataLoader(train_set, batch_size=args.bs, shuffle=True,
                                  num_workers=args.workers, drop_last=True, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.bs, shuffle=False,
                                num_workers=args.workers, pin_memory=True)

        model = build_model(args.model, max_disp=args.max_disp,
                            yolo_scale=args.yolo_scale).to(device)
        print(f"model={args.model}  params={count_parameters(model) / 1e6:.2f}M  "
              f"device={device}  loss={args.loss}")
        if args.init:
            if args.resume:
                raise SystemExit("--init and --resume are mutually exclusive")
            ck = torch.load(args.init, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            print(f"warm-started from {args.init} (epoch {ck.get('epoch', '?')})")

        fit(model, train_loader, val_loader, args, device)
    except Exception:
        log_exception(args)
        raise


if __name__ == "__main__":
    main()
