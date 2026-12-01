from .baseline_net import FastStereoNet, FastStereoNetFxb
from .stereo_conv_net import StereoConvNet
from .stereo_conv3d_net import StereoConv3DNet
from .temporal_net import TempoBandNet
from .mobilenet_stereo import MobileStereoNet, MobileStereoNetFxb
from .anynet_stereo import AnyStereoNet, AnyStereoNetFxb
from .blind_spot_net import BlindSpotStereoNet
from .common import count_parameters, upsample_disp

# Blind-spot wrapper naming: "bs_" + any single-frame fxb backbone, e.g.
# bs_siam2d_2dun_fxb. The prefix keeps the "_fxb" suffix intact, which is what
# train.run_window and scripts/blind_spot_bracket.py dispatch on, so the
# wrapped model is called with (left, right, fxb) like its backbone.
BLIND_SPOT_PREFIX = "bs_"

# Every name build_model accepts, defined HERE because this is the only module
# that knows them. train_tartanair.py and evaluate.py both import this list;
# each used to keep its own copy, and evaluate.py's went stale - it never
# learned pyr2d_casc2d_fxb, so the one architecture with a reported
# generalization failure could not be evaluated with the project's own
# evaluation script.
BASE_MODEL_CHOICES = [
    "siam2d_3dhg", "siam2d_3dhg_fxb", "siam2d_2dun_fxb",
    "c3d_3dhg_10_fxb", "c3d_3dhg_3_fxb", "siam2d_egomotion_fxb",
    "mobile2d_3dhg", "mobile2d_3dhg_fxb", "pyr2d_casc2d",
    "pyr2d_casc2d_fxb", "yolo2d_3dhg", "yolo2d_3dhg_fxb",
]

# Temporal backbones are excluded on purpose, not by oversight: they need a
# different forward signature (K, state, rel_pose) AND the bracket showed
# TempoBandNet's temporal path buys nothing in blind spots, so wrapping it
# would be measuring the wrong thing. See models/blind_spot_net.py's SCOPE.
_BLIND_SPOT_EXCLUDED = ("siam2d_egomotion_fxb", "c3d_3dhg_10_fxb",
                        "c3d_3dhg_3_fxb")

# Derived, not listed, so the two cannot drift: every fxb backbone that is not
# temporal gets a "bs_" sibling.
BLIND_SPOT_CHOICES = [BLIND_SPOT_PREFIX + m for m in BASE_MODEL_CHOICES
                      if m.endswith("_fxb") and m not in _BLIND_SPOT_EXCLUDED]
MODEL_CHOICES = BASE_MODEL_CHOICES + BLIND_SPOT_CHOICES


def build_model(name, max_disp=128, **kw):
    if name.startswith(BLIND_SPOT_PREFIX):
        base_name = name[len(BLIND_SPOT_PREFIX):]
        if base_name in _BLIND_SPOT_EXCLUDED:
            raise ValueError(
                f"'{name}': the blind-spot wrapper does not support the "
                f"temporal backbone '{base_name}' - it takes a different "
                f"forward signature, and measurements in "
                f"scripts/blind_spot_bracket.py show its temporal path gives "
                f"no advantage in blind spots, so wrapping it would not test "
                f"the mechanism. See models/blind_spot_net.py.")
        if not base_name.endswith("_fxb"):
            raise ValueError(
                f"'{name}': the blind-spot wrapper needs an fxb-conditioned "
                f"backbone (one whose forward takes fxb); got '{base_name}'")
        base = build_model(base_name, max_disp=max_disp, **kw)
        return BlindSpotStereoNet(base, max_disp=max_disp,
                                  ch=kw.get("bs_ch", 32),
                                  freeze_base=kw.get("freeze_base", False))
    return _build_base(name, max_disp=max_disp, **kw)


def _build_base(name, max_disp=128, **kw):
    if name == "siam2d_3dhg":
        return FastStereoNet(max_disp=max_disp)
    if name == "siam2d_3dhg_fxb":
        return FastStereoNetFxb(max_disp=max_disp)
    if name == "siam2d_2dun_fxb":
        return StereoConvNet(max_disp=max_disp)
    if name in ("c3d_3dhg_10_fxb", "c3d_3dhg_3_fxb"):
        # Same architecture either way - the T=10 vs T=3 window length that
        # gives the two --model names their different names/costs is a
        # dataset/dataloader parameter (Section 8 / Section 9), not a model one.
        return StereoConv3DNet(max_disp=max_disp)
    if name == "siam2d_egomotion_fxb":
        return TempoBandNet(max_disp=max_disp)
    if name == "mobile2d_3dhg":
        return MobileStereoNet(max_disp=max_disp)
    if name == "mobile2d_3dhg_fxb":
        return MobileStereoNetFxb(max_disp=max_disp)
    if name == "pyr2d_casc2d":
        return AnyStereoNet(max_disp=max_disp)
    if name == "pyr2d_casc2d_fxb":
        return AnyStereoNetFxb(max_disp=max_disp)
    if name == "yolo2d_3dhg":
        # Imported lazily: this is the only model that needs ultralytics, and
        # training any of the others should not require it to be installed.
        from .yolo_stereo import YoloStereoNet
        return YoloStereoNet(max_disp=max_disp,
                             scale=kw.get("yolo_scale", "n"),
                             full_res_refine=kw.get("yolo_refine", True))
    if name == "yolo2d_3dhg_fxb":
        from .yolo_stereo import YoloStereoNetFxb
        return YoloStereoNetFxb(max_disp=max_disp,
                                scale=kw.get("yolo_scale", "n"),
                                full_res_refine=kw.get("yolo_refine", True))
    raise ValueError(f"unknown model '{name}'")
