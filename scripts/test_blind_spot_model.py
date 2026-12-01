"""Invariants of the blind-spot module and the occlusion-aware loss.

Each check guards a property the design claims, and each would fail silently
in training if it broke - a loss that quietly changed would invalidate every
comparison against an existing run, and a gate that leaked would regress the
80% of pixels that already work while looking like a blind-spot result.

Run:  stereo_env/bin/python scripts/test_blind_spot_model.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from losses import build_loss                                   # noqa: E402
from models import build_model                                  # noqa: E402
from models.blind_spot_net import (out_of_frame_mask,           # noqa: E402
                                   warp_right_to_left)

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILED.append(name)


def main():
    torch.manual_seed(0)
    B, H, W = 2, 64, 96
    left = torch.rand(B, 3, H, W)
    right = torch.rand(B, 3, H, W)
    gt = torch.rand(B, 1, H, W) * 40 + 1
    valid = (torch.rand(B, 1, H, W) > 0.1).float()
    blind = torch.zeros(B, 2, H, W)
    blind[:, 0, :, 20:30] = 1.0          # a fake occlusion band
    blind[:, 1, :, :5] = 1.0             # a fake out-of-frame strip
    blind = blind * valid                # labels are a subset of valid

    print("loss: backward compatibility")
    base = build_loss("logl1")
    withbs = build_loss("logl1", w_det=1.0, w_blind=1.0)
    out = {"disp": torch.rand(B, 1, H, W) * 40 + 1,
           "blind_logits": torch.randn(B, 2, H, W), "aux": []}

    l_old = base(out, gt, valid)
    l_new_nolabels = withbs(out, gt, valid, blind=None)
    check("blind=None reproduces the previous loss exactly",
          torch.equal(l_old, l_new_nolabels),
          f"{l_old.item():.6f} vs {l_new_nolabels.item():.6f}")

    l_labels = withbs(out, gt, valid, blind=blind)
    check("passing labels changes the loss", not torch.equal(l_old, l_labels),
          f"{l_old.item():.4f} -> {l_labels.item():.4f}")

    # w_det=0, w_blind=0 with labels present must also be a no-op: that is what
    # makes "labels on" and "loss changed" independently ablatable.
    neutral = build_loss("logl1", w_det=0.0, w_blind=0.0)
    check("w_det=0 and w_blind=0 is a no-op even with labels",
          torch.equal(l_old, neutral(out, gt, valid, blind=blind)))

    # The occlusion-aware term must be driven by error INSIDE blind spots only.
    wb = build_loss("logl1", w_det=0.0, w_blind=1.0)
    perfect_blind = {"disp": gt.clone(), "aux": []}
    bad_blind = {"disp": gt.clone(), "aux": []}
    bmask = (blind.sum(1, keepdim=True) > 0.5) & (valid > 0.5)
    bad_blind["disp"] = torch.where(bmask, gt * 3.0, gt)
    l_perfect = wb(perfect_blind, gt, valid, blind=blind)
    l_bad = wb(bad_blind, gt, valid, blind=blind)
    check("the blind term penalises error inside blind spots",
          l_bad > l_perfect, f"{l_perfect.item():.4f} -> {l_bad.item():.4f}")

    # ... and must be blind to error only OUTSIDE them, relative to the base
    # loss. Compare how much of the increase the extra term accounts for.
    vis_only = torch.where(bmask, gt, gt * 3.0)
    l_vis = wb({"disp": vis_only, "aux": []}, gt, valid, blind=blind)
    l_vis_base = build_loss("logl1", w_det=0.0, w_blind=0.0)(
        {"disp": vis_only, "aux": []}, gt, valid, blind=blind)
    check("the blind term adds nothing for a visible-only error",
          torch.allclose(l_vis, l_vis_base, atol=1e-6),
          f"{l_vis.item():.6f} vs {l_vis_base.item():.6f}")

    print("\ndetection BCE")
    wd = build_loss("logl1", w_det=1.0, w_blind=0.0)
    confident_right = {"disp": gt.clone(), "aux": [],
                       "blind_logits": (blind * 20 - 10)}
    confident_wrong = {"disp": gt.clone(), "aux": [],
                       "blind_logits": -(blind * 20 - 10)}
    l_right = wd(confident_right, gt, valid, blind=blind)
    l_wrong = wd(confident_wrong, gt, valid, blind=blind)
    check("correct detection scores far better than inverted",
          l_wrong > l_right, f"{l_right.item():.4f} vs {l_wrong.item():.4f}")

    print("\nmodule geometry")
    # out_of_frame must agree with occlusion.py's rule on an exact case.
    d = torch.zeros(1, 1, 4, 10)
    d[0, 0, :, 3] = 5.0        # column 3 with disp 5 -> 3-5 = -2 < 0
    m = out_of_frame_mask(d)
    check("out_of_frame_mask marks exactly x - d < 0",
          m[0, 0, 0, 3] == 1.0 and m.sum() == 4, f"sum={m.sum().item()}")

    # A zero disparity must make the warp an identity.
    ident = warp_right_to_left(right, torch.zeros(B, 1, H, W))
    check("zero disparity warps right to itself",
          torch.allclose(ident, right, atol=1e-5))

    print("\ngating")
    model = build_model("bs_siam2d_2dun_fxb", max_disp=128).eval()
    with torch.no_grad():
        o = model(left, right, torch.tensor([80.0, 80.0]))
    check("zero-init module is an exact no-op at construction",
          torch.allclose(o["disp"], o["disp_base"], atol=1e-6))

    # With the filling conv perturbed, the change must be confined to where
    # the gate is non-zero.
    torch.nn.init.normal_(model.module.fill.weight, std=0.1)
    with torch.no_grad():
        o2 = model(left, right, torch.tensor([80.0, 80.0]))
    delta = (o2["disp"] - o2["disp_base"]).abs()
    leaked = (delta > 1e-4) & (o2["blind_gate"] < 1e-6)
    check("refinement cannot change a pixel the gate has closed",
          not leaked.any(), f"{int(leaked.sum())} leaked pixel(s)")
    check("refinement does change something where the gate is open",
          delta.max() > 1e-4, f"max |delta|={delta.max().item():.4f}")

    print(f"\n{len(FAILED)} failure(s)" + (f": {FAILED}" if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
