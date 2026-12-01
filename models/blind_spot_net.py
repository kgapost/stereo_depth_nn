"""Blind-spot detection and filling as a bolt-on module over any 2D backbone.

Every design decision here is traceable to a number in
scripts/blind_spot_bracket.py, which measured the problem before any of this
was built. The findings that shaped it:

  * ~43% of the reported depth MAE comes from the ~20% of pixels that are
    blind, on every one of 6 checkpoints. So the prize is real and large.
  * The non-learned background-fill floor is ZERO or negative - it makes the
    pooled metric worse on 6 of 7 runs. So filling has to be learned, and
    there is no heuristic baseline eating into the gain.
  * Occlusion detection from the predicted disparity alone scores F1 0.18-0.37
    and its recall gets WORSE as the disparity gets smoother (0.270 for the
    best 2dun, 0.106 for casc2d), because a well-regularised disparity
    produces fewer forward-warp collisions. Detection therefore cannot be
    bootstrapped from geometry and needs supervision.
  * out_of_frame detection already scores F1 0.92 from the exact rule
    x - d < 0, and its depth MAE is at or below the visible stratum because
    those pixels are near-field and depth error scales as z^2/fxb. It is not
    worth learning and not worth much. ~94% of the prize is occlusion.

WHY A WRAPPER RATHER THAN A NEW ARCHITECTURE. The contribution is meant to
bolt onto a backbone someone else trained - that is what makes it checkable
against published numbers later, instead of being an improvement over this
project's homegrown nets. It takes only the left image and the base
disparity, so nothing about it is specific to how the base produced them.

FOUR DESIGN DECISIONS WORTH DEFENDING

1. THE REFINEMENT IS A GATED RESIDUAL, not a free re-prediction. The output is
   disp0 + gate * residual, where `gate` is the predicted blind-spot
   probability. Visible pixels are therefore left alone *by construction*
   rather than by hoping the optimiser learns to leave them alone. The bracket
   says the visible stratum is already at 0.85 m and holds 80% of the pixels,
   so a module that re-predicts everything risks losing more there than it can
   possibly win in the blind 20%. This makes that failure structurally
   impossible.

2. THE PHOTOMETRIC WARP RESIDUAL IS AN INPUT. Right image sampled into the
   left frame by the base disparity, differenced against the left image. This
   is the same evidence the ground-truth generator uses - occlusion.py's
   left-right consistency test - and it is what lets a learned detector beat
   the forward-warp test: the warp test sees only geometry (which disparities
   collide), while the residual sees that the pixel does not actually match
   anything. It costs one grid_sample.

3. OUT_OF_FRAME IS COMPUTED, NOT LEARNED, and handed in as an input channel.
   It is the deterministic rule x - d < 0 and already scores F1 0.92, so
   spending capacity to learn it would be spending it to reproduce arithmetic.
   The head still emits a logit for it, purely so the training signal and the
   reported metrics cover both channels symmetrically.

4. THE RECEPTIVE FIELD IS WIDE AND HORIZONTAL. An occlusion band's width in
   pixels is the disparity jump that created it, so filling one means reaching
   across it to the background on the far side - up to ~128 px at this
   project's --max-disp. A 3x3 stack cannot see that far, and the geometry is
   purely along scanlines, so the dilations grow horizontally only:
   1, 2, 4, 8, 16 gives +-62 px of horizontal reach for the cost of five 3x3
   layers, while vertical reach stays at +-5 px where it belongs.

SCOPE. Single-frame fxb backbones only. Wrapping TempoBandNet is deliberately
left out: the bracket showed its temporal path buys nothing where occlusion
needs it (uniform ~1.11x worse than the single-frame net across every
stratum), so making temporal history actually serve filling is a design
problem in its own right and not a matter of wrapping the same module around
it. See the module docstring of occlusion.py for the label semantics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import conv_bn_relu


def _conv_hdil(in_ch, out_ch, dilation):
    """3x3 conv dilated HORIZONTALLY only, with BN+ReLU.

    Vertical dilation stays 1: occlusion is a per-scanline phenomenon, so
    reach is needed across columns, not down rows. Padding is asymmetric to
    match, which keeps the output the same size as the input.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, 1, padding=(1, dilation),
                  dilation=(1, dilation), bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def warp_right_to_left(right, disp):
    """Sample `right` into the left frame using `disp` (full-res px units).

    A left pixel at column x matches right column x - d. Where that lands
    outside the image grid_sample returns zeros, which is itself the signal
    for out_of_frame, so no masking is applied here.
    """
    B, _, H, W = disp.shape
    ys, xs = torch.meshgrid(
        torch.arange(H, device=disp.device, dtype=disp.dtype),
        torch.arange(W, device=disp.device, dtype=disp.dtype),
        indexing="ij")
    xr = xs.unsqueeze(0).unsqueeze(0) - disp
    # grid_sample wants [-1, 1]; align_corners=True matches the integer-pixel
    # convention disparity is expressed in.
    gx = 2.0 * xr / max(W - 1, 1) - 1.0
    gy = 2.0 * ys.unsqueeze(0).unsqueeze(0).expand_as(gx) / max(H - 1, 1) - 1.0
    grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
    return F.grid_sample(right, grid, mode="bilinear",
                         padding_mode="zeros", align_corners=True)


def out_of_frame_mask(disp):
    """The exact out_of_frame rule, x - d < 0, as a float mask.

    Matches occlusion.blind_spot_channels' `np.rint(xs - disp) < 0` up to the
    rounding, which is left out because a hard rint has no gradient and this
    is consumed as an input feature rather than a prediction.
    """
    B, _, H, W = disp.shape
    xs = torch.arange(W, device=disp.device, dtype=disp.dtype)
    return ((xs.view(1, 1, 1, W) - disp) < 0).to(disp.dtype)


class BlindSpotModule(nn.Module):
    """Detection head + gated filling refinement over a base disparity.

    Returns logits for (occluded, out_of_frame) and a refined disparity. Both
    run at full resolution, because the labels are full resolution and the
    occluders that matter are thin - scripts/verify_occlusion_gt.py found the
    forward-warp test missing 28.6% of real occlusions precisely because thin
    occluders never land on the pixel grid, and downsampling here would
    reintroduce that blindness on the prediction side.
    """

    def __init__(self, ch=32, max_disp=128, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        # left RGB (3) + base disp (1) + warp residual (1) + out_of_frame (1)
        self.stem = conv_bn_relu(6, ch)
        self.trunk = nn.ModuleList([_conv_hdil(ch, ch, d) for d in dilations])
        self.detect = nn.Conv2d(ch, 2, 3, 1, 1)
        self.fill = nn.Conv2d(ch, 1, 3, 1, 1)
        self.max_disp = max_disp
        # Start as a no-op: zero-init the filling conv so an untrained module
        # returns the base disparity exactly. Without this the first epochs
        # actively damage a backbone that is already decent, and when the base
        # is frozen the run would start from a worse number than it is trying
        # to beat.
        nn.init.zeros_(self.fill.weight)
        nn.init.zeros_(self.fill.bias)

    def forward(self, left, right, disp0):
        oof = out_of_frame_mask(disp0)
        resid = (left - warp_right_to_left(right, disp0)).abs().mean(
            dim=1, keepdim=True)
        # Disparity scaled to ~[0, 1] so the module is not sensitive to
        # --max-disp, and the residual is already in image units.
        x = torch.cat([left, disp0 / self.max_disp, resid, oof], dim=1)
        x = self.stem(x)
        for layer in self.trunk:
            x = layer(x)
        logits = self.detect(x)
        residual = self.fill(x) * self.max_disp

        # The gate is the union of the two channels: learned occlusion, and
        # the computed out_of_frame rule. The computed part is detached - it
        # is evidence, not something to backpropagate a disparity error into.
        gate = torch.maximum(torch.sigmoid(logits[:, 0:1]), oof.detach())
        disp = (disp0 + gate * residual).clamp(min=0.0, max=float(self.max_disp))
        return {"disp": disp, "blind_logits": logits, "blind_gate": gate,
                "warp_residual": resid}


class BlindSpotStereoNet(nn.Module):
    """A single-frame fxb stereo backbone with blind-spot detection + filling.

    `out["disp"]` is the refined disparity, so every existing metric and loss
    scores the finished product with no changes. `out["disp_base"]` keeps the
    backbone's own prediction, which is what makes the ablation free: the
    difference between the two columns is exactly what the module contributed.

    `freeze_base=True` trains the module alone on a fixed backbone. That is
    the configuration the paper wants first, for two reasons: it isolates the
    contribution from any change in the backbone, and it is the form that
    transfers to a public pretrained model, which is the answer to "your
    baseline is homegrown".
    """

    def __init__(self, base, max_disp=128, ch=32, freeze_base=False):
        super().__init__()
        self.base = base
        self.module = BlindSpotModule(ch=ch, max_disp=max_disp)
        self.freeze_base = freeze_base
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_base:
            # Keep the frozen backbone's BatchNorm in eval mode. Otherwise its
            # running statistics keep updating and the "frozen" baseline
            # silently drifts, which would make the ablation meaningless.
            self.base.eval()
        return self

    def forward(self, left, right, fxb):
        if self.freeze_base:
            with torch.no_grad():
                base_out = self.base(left, right, fxb)
            disp0 = base_out["disp"].detach()
        else:
            base_out = self.base(left, right, fxb)
            disp0 = base_out["disp"]

        out = self.module(left, right, disp0)
        out["disp_base"] = disp0
        # Deep supervision on the backbone's own aux scales is passed through
        # only when the backbone is being trained; supervising a frozen
        # backbone's intermediates would add gradient-free loss terms that
        # just add noise to the reported train_loss.
        out["aux"] = [] if self.freeze_base else base_out.get("aux", [])
        return out
