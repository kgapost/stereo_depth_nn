"""Check that eval_view() gives a deterministic, un-augmented validation set.

Guards four properties that the --val-augment fix depends on, each of which
would fail silently if it broke:

  1. The view shares the parent's index exactly, so train/val splits computed
     on the two line up pixel for pixel. If this drifted, the val subset would
     address different windows than the train subset excluded, and the split
     would silently leak training data into validation.
  2. The view is deterministic: two reads of the same window are identical.
     This is the whole point of the fix.
  3. The augmented parent is NOT deterministic, i.e. the thing being fixed is
     real and this test would have caught it.
  4. The view does not disturb the parent - reading one must not consume RNG
     state the other depends on, and flipping flags on the copy must not flip
     them on the original.

Run:  stereo_env/bin/python scripts/test_val_augment.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stereo_datasets import TartanAirDataset        # noqa: E402

DATA = os.path.expanduser("~/datasets/tartanair")
FAILED = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILED.append(name)


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a if torch.is_tensor(a[k]))


def main():
    print("building dataset (one corpus scan)...")
    ds = TartanAirDataset(DATA, camera="front", envs=["Office"], window=1,
                          crop=(480, 640), augment=True, max_disp=128)
    view = ds.eval_view()
    print(f"  {len(ds.sequences)} sequences, {len(ds)} windows")

    # 1. shared index
    check("view shares the parent's index",
          len(view) == len(ds) and view.index is ds.index
          and view.sequences is ds.sequences,
          f"{len(view)} vs {len(ds)} windows")

    # 2. the view is deterministic
    i = len(ds) // 2
    np.random.seed(7)
    a = view[i]
    np.random.seed(99)          # deliberately different RNG state
    b = view[i]
    check("view is deterministic across differing RNG state", same(a, b))

    # 3. the parent is not - the bug being fixed is real
    np.random.seed(7)
    c = ds[i]
    np.random.seed(99)
    d = ds[i]
    check("augmented parent IS non-deterministic (the bug is real)",
          not same(c, d))

    # 4. independence of the two objects
    check("parent keeps augment=True after eval_view()", ds.augment is True)
    check("view has augment=False", view.augment is False)

    # A centre crop is what the view should produce: compare against the
    # documented non-augment path (H-ch)//2, (W-cw)//2 by re-reading with the
    # parent's flag temporarily off.
    ds.augment = False
    e = ds[i]
    ds.augment = True
    check("view matches the parent's own augment=False output", same(a, e))

    # Blind-spot override, the other half of eval_view's contract.
    try:
        bview = ds.eval_view(blind_spots=True)
        s = bview[i]
        ok = ("blind_spot" in s and s["blind_spot"].shape[1] == 2
              and "blind_spot" not in a)
        check("eval_view(blind_spots=True) adds the 2-channel target",
              ok, str(tuple(s["blind_spot"].shape)))
        check("blind-spot override does not leak to the parent",
              ds.blind_spots is False)
    except Exception as exc:                                  # noqa: BLE001
        check("eval_view(blind_spots=True)", False, f"{type(exc).__name__}: {exc}")

    print(f"\n{len(FAILED)} failure(s)" + (f": {FAILED}" if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
