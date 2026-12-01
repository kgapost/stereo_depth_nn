"""Check the blind-spot wiring in stereo_datasets.py against four risks.

 1. REGRESSION. With `blind_spots=False`, every tensor a sample carries must be
    bit-identical to what the loader produced before the change. The Round 2/3
    baselines are the paper's comparison points; if the data pipeline shifted
    under them they would all have to be re-run. Compared against the previous
    revision of the module, loaded side by side.

 2. LABEL FIDELITY. The channels that come out of the loader must equal what
    occlusion.py produces when driven directly off the same depth files, which
    is the form scripts/verify_occlusion_gt.py validated against SGBM. A loader
    that quietly disagrees with the validated path would invalidate the
    evidence collected for it.

 3. CROP GEOMETRY - the one that is easy to get wrong. A pixel's stereo match
    can lie in a column that a horizontal crop throws away, so labels computed
    after cropping would read window edges as occlusions. Labels must therefore
    equal the full-frame labels sliced to the crop window, not labels derived
    from the cropped depth.

 4. The refusal to run on sequences with no right-camera depth, rather than
    silently falling back to the weaker test.

Usage:
    python scripts/test_blind_spot_loader.py --data ~/datasets/tartanair
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stereo_datasets as new_sd                                   # noqa: E402
from occlusion import blind_spot_channels                          # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILED.append(name)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def extract_old_revision(rev):
    """Write stereo_datasets.py as of `rev` to a temp file and return its path.

    Keeping the baseline in git rather than in a scratch file is what stops
    check 1 from quietly becoming a no-op: the scratch copy did not survive
    between sessions, and a missing baseline reads as one FAIL among passes
    rather than as "the regression check did not run".
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        blob = subprocess.run(
            ["git", "-C", repo, "show", f"{rev}:stereo_datasets.py"],
            capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        check("previous revision available", False,
              f"could not extract {rev}:stereo_datasets.py ({exc})")
        return None
    fd, path = tempfile.mkstemp(prefix=f"stereo_datasets_{rev}_", suffix=".py")
    with os.fdopen(fd, "wb") as f:
        f.write(blob)
    print(f"regression baseline: {rev}:stereo_datasets.py -> {path}")
    return path


def test_regression(old_path, data, envs):
    if old_path is None:
        return
    print("\n=== 1. blind_spots=False is unchanged from the previous revision ===")
    if not os.path.exists(old_path):
        check("previous revision available", False, f"not found: {old_path}")
        return
    old_sd = load_module(old_path, "old_stereo_datasets")

    for crop, augment in [(None, False), ((480, 640), False), ((480, 480), False),
                          ((480, 640), True)]:
        kw = dict(roots=data, envs=envs, crop=crop, augment=augment, window=1)
        old = old_sd.TartanAirDataset(**kw)
        new = new_sd.TartanAirDataset(**kw)
        if len(old) != len(new):
            check(f"crop={crop} augment={augment}", False,
                  f"index length {len(old)} vs {len(new)}")
            continue

        worst, nbad = 0.0, 0
        for item in np.linspace(0, len(old) - 1, 6).astype(int):
            # Augmentation draws from np.random inside __getitem__, so both
            # revisions must see the same stream to be comparable at all.
            np.random.seed(1234)
            a = old[int(item)]
            np.random.seed(1234)
            b = new[int(item)]
            if set(a) != set(b):
                nbad += 1
                continue
            for k in a:
                if not torch.equal(a[k], b[k]):
                    nbad += 1
                    worst = max(worst, float((a[k] - b[k]).abs().max()))
        check(f"crop={crop} augment={augment}", nbad == 0,
              f"{len(old)} windows, 6 sampled" if nbad == 0
              else f"{nbad} tensors differ, max |delta| {worst:g}")


def test_label_fidelity(data, envs):
    print("\n=== 2. loader labels == occlusion.py driven off the files directly ===")
    ds = new_sd.TartanAirDataset(roots=data, envs=envs, crop=None, window=1,
                                 blind_spots=True)
    seq = ds.sequences[0]
    lefts, rights, depths = seq["files"]
    fxb = seq["calib"]["fx"] * seq["calib"]["baseline_m"]

    agree = True
    for i in [0, len(depths) // 2, len(depths) - 1]:
        dl = new_sd.read_tartanair_depth(depths[i])
        dr = new_sd.read_tartanair_depth(seq["rdepths"][i])

        valid = (dl > 0.2) & (dl < ds.max_depth)
        disp = np.where(valid, fxb / np.maximum(dl, 1e-3), 0.0).astype(np.float32)
        valid &= disp < ds.max_disp
        disp_r = np.where((dr > 0.2) & (dr < ds.max_depth),
                          fxb / np.maximum(dr, 1e-3), 0.0).astype(np.float32)
        want = blind_spot_channels(disp, valid=valid, disp_right=disp_r)

        # Find the window whose first frame is this frame index.
        item = next((n for n, (sid, idxs) in enumerate(ds.index)
                     if sid == 0 and idxs[0] == i), None)
        if item is None:
            continue
        got = ds[item]["blind_spot"][0].numpy()
        for c, key in enumerate(("occluded", "out_of_frame")):
            if not np.array_equal(got[c] > 0.5, want[key]):
                agree = False
                n_diff = int((got[c] > 0.5).astype(int).sum()
                             - want[key].astype(int).sum())
                print(f"       frame {i} channel {key}: {n_diff:+d} pixels")
    check("channels match the validated direct computation", agree)

    # Coverage, against the figures occlusion.py documents (pooled 6.37% / 3.38%,
    # but varying 6.4x by environment - a single-env number will not match).
    occ, oof, nval = 0, 0, 0
    for item in np.linspace(0, len(ds) - 1, 30).astype(int):
        s = ds[int(item)]
        bs, v = s["blind_spot"][0].numpy(), s["valid"][0, 0].numpy() > 0.5
        occ += int((bs[0] > 0.5).sum()); oof += int((bs[1] > 0.5).sum())
        nval += int(v.sum())
    print(f"       coverage over 30 windows: occluded {occ / max(nval,1)*100:.2f}%  "
          f"out_of_frame {oof / max(nval,1)*100:.2f}%  (pooled over all 6 envs: 6.37% / 3.38%)")

    # The two channels must not overlap: the model head and loss treat them as
    # separate classes, and occlusion.py promises mutual exclusivity.
    s = ds[0]["blind_spot"][0].numpy()
    check("channels are mutually exclusive",
          int(((s[0] > 0.5) & (s[1] > 0.5)).sum()) == 0)

    # valid must be untouched by turning labels on: occluded pixels still carry
    # supervisable ground truth, and the module's whole point is filling them.
    plain = new_sd.TartanAirDataset(roots=data, envs=envs, crop=None, window=1)
    check("valid is unaffected by blind_spots=True",
          torch.equal(plain[0]["valid"], ds[0]["valid"]))


def test_crop_geometry(data, envs):
    print("\n=== 3. labels survive a horizontal crop (derived before the cut) ===")
    full = new_sd.TartanAirDataset(roots=data, envs=envs, crop=None, window=1,
                                   blind_spots=True)
    W = full.sequences[0]["size"][0]

    for crop in [(480, 640), (480, 480), (384, 320)]:
        ch, cw = crop
        cropped = new_sd.TartanAirDataset(roots=data, envs=envs, crop=crop,
                                          window=1, blind_spots=True,
                                          augment=False)
        H = full[0]["disp"].shape[-2]
        y0, x0 = (H - ch) // 2, (W - cw) // 2
        want = full[0]["blind_spot"][0].numpy()[:, y0:y0 + ch, x0:x0 + cw]
        got = cropped[0]["blind_spot"][0].numpy()
        same = np.array_equal(got > 0.5, want > 0.5)
        n = int((np.abs((got > 0.5).astype(int) - (want > 0.5).astype(int))).sum())
        check(f"crop={crop} (x0={x0}, {'full' if cw == W else 'cut'} width)",
              same, "" if same else f"{n} pixels differ from full-frame labels")

        # A naive implementation computes labels from the already-cropped
        # depth. When the crop really cuts columns that is wrong, so confirm
        # this test could actually catch it.
        if cw < W:
            d = cropped[0]["disp"][0, 0].numpy()
            v = cropped[0]["valid"][0, 0].numpy() > 0.5
            naive = blind_spot_channels(d, valid=v, disp_right=None)
            n_naive = int(np.abs(naive["occluded"].astype(int)
                                 - (got[0] > 0.5).astype(int)).sum())
            print(f"       (a crop-then-label implementation would differ on "
                  f"{n_naive} pixels, so this check has teeth)")


def test_missing_right_depth(data, envs, tmpdir):
    print("\n=== 4. refuses sequences with no right-camera depth ===")
    ds = new_sd.TartanAirDataset(roots=data, envs=envs, crop=None, window=1)
    ds.sequences[0]["rdepths"] = None          # simulate an incomplete download
    ds.blind_spots, ds.allow_warp_fallback = True, False
    try:
        ds._check_right_depth()
        check("raises when right depth is missing", False, "no exception")
    except FileNotFoundError as e:
        check("raises when right depth is missing", "28.6%" in str(e),
              "message cites the measured cost" if "28.6%" in str(e)
              else "message does not explain why it matters")

    ds.allow_warp_fallback = True
    try:
        ds._check_right_depth()
        check("allow_warp_fallback=True opts in", True)
    except FileNotFoundError:
        check("allow_warp_fallback=True opts in", False, "still raised")

    # And the fallback must actually produce labels, not crash.
    ds2 = new_sd.TartanAirDataset(roots=data, envs=envs, crop=None, window=1,
                                  blind_spots=True, allow_warp_fallback=True)
    ds2.sequences[0]["rdepths"] = None
    bs = ds2[0]["blind_spot"]
    check("warp fallback yields usable labels",
          bs.shape[1] == 2 and float(bs.sum()) > 0,
          f"shape {tuple(bs.shape)}, {float((bs[0,0]>0.5).float().mean())*100:.2f}% occluded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/datasets/tartanair"))
    ap.add_argument("--envs", nargs="+", default=["Ocean"])
    ap.add_argument("--old", default=None,
                    help="a previous revision of stereo_datasets.py to "
                         "regression-test against. Default: extract the "
                         "commit that introduced the blind-spot labels from "
                         "git, so the check does not depend on a scratch file "
                         "surviving between sessions - which is exactly how it "
                         "silently stopped running.")
    ap.add_argument("--old-rev", default="48a58e8",
                    help="the git revision --old is extracted from when not "
                         "given explicitly (default: the commit that added "
                         "the blind-spot labels)")
    a = ap.parse_args()

    old = a.old
    if old is None:
        old = extract_old_revision(a.old_rev)

    test_regression(old, a.data, a.envs)
    test_label_fidelity(a.data, a.envs)
    test_crop_geometry(a.data, a.envs)
    test_missing_right_depth(a.data, a.envs, None)

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED: " + ", ".join(FAILED))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
