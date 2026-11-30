"""Final test-set pass: evaluate every run under --runs-dir on the held-out
Ocean environment (excluded from train/val via --test-envs). Reuses
eval_all's dataset cache, load_model and evaluate_split.

The model name comes from the checkpoint's own recorded args, not from
parsing the directory name. _parse_run_name only understands the
f"{model}_bs{bs}_lr{lr}_{loss}" pattern that run_grid_search produces, and it
returns None for every directory named any other way -- which is all of
runs_v3, where runs are named by what varies (seed, stride, data fraction).
Those runs were silently skipped, and with nothing collected the script then
died on an empty row list. The checkpoint knows which model it holds, so ask
it; the directory name is only a fallback for pre-existing grid runs.
"""
import argparse, csv, os, sys, torch
from torch.utils.data import Subset
from eval_all import (_DatasetCache, _parse_run_name, cap_windows,
                      evaluate_split, load_model)
from eval_all import default_window

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", default="runs_v2")
ap.add_argument("--env", default="Ocean")
ap.add_argument("--max-windows", type=int, default=0, help="0 = all")
ap.add_argument("--eval-bs", type=int, default=8)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--ckpts", nargs="+", default=["best", "last"],
                choices=["best", "last"])
ap.add_argument("--out", default=None,
                help="CSV path (default: <runs-dir>/test_<env>.csv)")
a = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
cache, rows, skipped = _DatasetCache(), [], []
for name in sorted(os.listdir(a.runs_dir)):
    d = os.path.join(a.runs_dir, name)
    if not os.path.isdir(d):
        continue
    for tag in a.ckpts:
        ckp = os.path.join(d, f"{tag}.pth")
        if not os.path.exists(ckp):
            continue
        ck_args = torch.load(ckp, map_location="cpu", weights_only=False).get("args", {})
        if not isinstance(ck_args, dict):
            ck_args = vars(ck_args)
        parsed = _parse_run_name(name)
        model_name = ck_args.get("model") or (parsed[0] if parsed else None)
        if not model_name:
            skipped.append(f"{name}/{tag}.pth (no 'model' in args, name unparseable)")
            continue
        window = ck_args.get("window") or default_window(model_name)
        ds = cache.get(data=ck_args["data"], camera=ck_args.get("camera", "front"),
                       difficulty=ck_args.get("difficulty"), envs=[a.env],
                       scale=ck_args.get("scale", 1.0), window=window,
                       frame_stride=ck_args.get("frame_stride", 1),
                       crop=ck_args.get("crop", "480x640"),
                       max_disp=ck_args.get("max_disp", 128))
        sub = Subset(ds, list(range(len(ds))))
        sub = cap_windows(sub, a.max_windows or None, 123)
        model = load_model(model_name, ckp, ck_args, device)
        epe, d1, mae, n, ms = evaluate_split(model, model_name, sub, device,
                                             a.eval_bs, a.workers)
        print(f"{name} {tag}: EPE={epe:.3f}px D1={d1:.2f}% depthMAE={mae:.3f}m "
              f"n={n} {ms:.1f}ms", flush=True)
        rows.append(dict(model=model_name, run=name, ckpt=tag, env=a.env,
                         seed=ck_args.get("seed", ""),
                         data_fraction=ck_args.get("data_fraction", ""),
                         epochs=ck_args.get("epochs", ""),
                         epe=f"{epe:.4f}", d1=f"{d1:.4f}",
                         depth_mae=f"{mae:.4f}", n=n, infer_ms=f"{ms:.2f}"))
        del model; torch.cuda.empty_cache()

for s in skipped:
    print(f"skipped {s}", file=sys.stderr)
if not rows:
    sys.exit(f"no evaluable runs under {a.runs_dir} "
             f"(looked for {'/'.join(a.ckpts)}.pth in each subdirectory)")
out = a.out or os.path.join(a.runs_dir, f"test_{a.env.lower()}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", out)
