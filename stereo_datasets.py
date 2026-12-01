"""PyTorch datasets for stereo depth training.

Two loaders share one sample format:
  - AirSimStereoDataset : sequences recorded by collect_dataset.py
  - TartanAirDataset    : the public TartanAir benchmark (also AirSim-generated),
                          for reproducible evaluation / extra training data.

A sample is a dict of tensors:
  left, right : (T, 3, H, W) float in [0, 1]   (T = temporal window, 1 for baseline)
  disp        : (T, 1, H, W) ground-truth disparity in pixels (left view)
  valid       : (T, 1, H, W) 1 where the disparity is supervisable
  rel_pose    : (T, 4, 4) T_cam_t<-cam_{t-1} in the *optical* frame
                (x right, y down, z forward); identity at t=0
  first       : (T,) 1.0 for the first frame of the window (no temporal prior)
  K           : (4,) fx, fy, cx, cy of the (possibly cropped) full-res image
  fxb         : ()  fx * baseline, so depth = fxb / disp
  blind_spot  : (T, 2, H, W) only when `blind_spots=True` - channel 0
                `occluded`, channel 1 `out_of_frame` (see occlusion.py)

`blind_spot` is a prediction TARGET, not a mask on supervision, and `valid`
deliberately does not change when it is switched on. An occluded pixel has
perfectly good ground-truth disparity - it is read out of the left depth map
like any other - and the point of the blind-spot module is that the network
should both flag the pixel and still fill in a depth for it. Masking those
pixels out of the loss would remove exactly the supervision the task needs.

AirSim poses are stored in world NED with the camera frame x=forward y=right
z=down; TartanAir uses the same convention. Both are converted to the optical
frame here so the models never see NED.
"""

import csv
import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

from occlusion import blind_spot_channels

# Permutation NED-style camera frame (x fwd, y right, z down) -> optical
# (x right, y down, z fwd): v_opt = P @ v_cam.
_P_CAM2OPT = np.array([[0.0, 1.0, 0.0],
                       [0.0, 0.0, 1.0],
                       [1.0, 0.0, 0.0]])


def quat_to_rot(qw, qx, qy, qz):
    """Rotation matrix from a (w, x, y, z) quaternion (maps body -> world)."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def world_T_optical(pos, quat_wxyz):
    """4x4 world-from-optical-camera transform from an AirSim/TartanAir pose."""
    T = np.eye(4)
    R_w_cam = quat_to_rot(*quat_wxyz)          # camera(NED-style) -> world
    T[:3, :3] = R_w_cam @ _P_CAM2OPT.T         # optical -> world
    T[:3, 3] = pos
    return T


def relative_pose(T_w_prev, T_w_cur):
    """T_cur<-prev = inv(T_w_cur) @ T_w_prev (both optical)."""
    return np.linalg.inv(T_w_cur) @ T_w_prev


class _StereoSequenceDataset(Dataset):
    """Common machinery: windows over sequences, cropping, augmentation."""

    def __init__(self, window=1, frame_stride=1, window_stride=None,
                 crop=None, augment=False, max_disp=128, max_depth=95.0,
                 blind_spots=False, allow_warp_fallback=False):
        """`blind_spots` adds the `blind_spot` target channels to every sample.

        `allow_warp_fallback` governs what happens for a sequence with no
        right-camera depth, where the left-right consistency test cannot run.
        It defaults to False, i.e. such a sequence is an error rather than a
        silent downgrade, because the fallback is measurably worse and not by
        a little: scripts/verify_occlusion_gt.py shows the forward-warp test
        missing 28.6% of real occlusions (thin occluders that never land on the
        left pixel grid). Training a detector against labels that omit a third
        of the positives would quietly cap what the module can learn, and the
        failure would look like a modelling problem rather than a data one.

        Cost, worth knowing before a long run: the extra right-depth decode
        plus the consistency test takes roughly a quarter to a third off
        loader throughput (measured ~97 -> ~73 windows/s at 8 workers, 480x640
        crops). Round 3's GPU side consumed ~75 windows/s, so with labels on at
        8 workers the loader goes back to being the limit. The box has 32
        cores and raising --workers recovers it; re-measure rather than
        trusting that ratio, since a model with a detection head is slower on
        the GPU and so needs less of the loader.
        """
        self.window = window
        self.frame_stride = frame_stride
        self.window_stride = window_stride or max(1, window // 2)
        self.crop = crop  # (H, W) or None
        self.augment = augment
        self.max_disp = max_disp
        self.max_depth = max_depth
        self.blind_spots = blind_spots
        self.allow_warp_fallback = allow_warp_fallback
        # index = list of (sequence_id, [frame indices of the window])
        self.index = []
        self.sequences = []  # per-seq dict: frames, calib, poses (T_w_opt list)

    def eval_view(self, blind_spots=None):
        """A copy of this dataset with augmentation off, sharing its index.

        Validation must not be augmented. Random crops and photometric jitter
        make the val metric a random variable over the *input*, not just over
        the model, which inflates every error bar computed from it and makes
        two runs' val numbers differ for a reason that has nothing to do with
        either model. Both trainers built their val_loader from the same
        dataset object as the train_loader - which carries augment=True - so
        every val number in this project's history was measured that way.

        This is a shallow copy on purpose. Re-instantiating the class would
        re-scan the corpus (a minute of startup on TartanAir) to rebuild an
        index that is identical, since `augment` affects only __getitem__.
        Nothing mutates `index` or `sequences` after construction, so sharing
        them is safe; only the flags are rebound.

        `blind_spots` optionally overrides the label switch, so evaluation can
        ask for blind-spot targets that training did not pay for, or skip them.
        """
        import copy as _copy
        view = _copy.copy(self)
        view.augment = False
        if blind_spots is not None:
            view.blind_spots = blind_spots
            # Only TartanAirDataset can verify right-camera depth up front;
            # the AirSim loader resolves it per sequence from calib.json.
            if blind_spots and hasattr(view, "_check_right_depth"):
                view._check_right_depth()
        return view

    def _build_index(self):
        for sid, seq in enumerate(self.sequences):
            n = len(seq["frames"])
            span = (self.window - 1) * self.frame_stride + 1
            for start in range(0, n - span + 1, self.window_stride):
                idxs = [start + k * self.frame_stride for k in range(self.window)]
                self.index.append((sid, idxs))

    def __len__(self):
        return len(self.index)

    # -- to be provided by subclasses -----------------------------------
    def _load_frame(self, seq, i):
        """Return (left_bgr uint8, right_bgr uint8, depth float32 meters)."""
        raise NotImplementedError

    def _load_right_depth(self, seq, i):
        """The RIGHT camera's depth in metres, or None if this corpus has none.

        Only read when `blind_spots` is on. It is a separate hook rather than a
        fourth return value from `_load_frame` so that the common path does no
        extra file I/O: right depth costs a PNG decode per frame and is useless
        to a run that is not training the blind-spot head.
        """
        return None

    def _disp_from_depth(self, depth, fxb, clamp_disp=True):
        """(disparity, valid) from a depth map, the one way for all callers.

        `clamp_disp=False` skips the `disp < max_disp` cut, which is right for
        the *right* camera's disparity: that map is only ever consulted as the
        lookup target of the left-right consistency test, and dropping its
        near-field pixels would make the test call them inconsistent - that is,
        would manufacture occlusions. Mirrors scripts/verify_occlusion_gt.py,
        which is where these labels were validated.
        """
        valid = (depth > 0.2) & (depth < self.max_depth)
        disp = np.where(valid, fxb / np.maximum(depth, 1e-3), 0.0).astype(np.float32)
        if clamp_disp:
            valid &= disp < self.max_disp
        return disp, valid

    # --------------------------------------------------------------------
    def __getitem__(self, item):
        sid, idxs = self.index[item]
        seq = self.sequences[sid]
        calib = seq["calib"]
        fx, fy, cx, cy = calib["fx"], calib["fy"], calib["cx"], calib["cy"]
        fxb = calib["fx"] * calib["baseline_m"]

        lefts, rights, disps, valids, rels, firsts = [], [], [], [], [], []
        blinds = []
        x0 = y0 = 0
        jitter = None
        for k, i in enumerate(idxs):
            left, right, depth = self._load_frame(seq, i)
            H, W = depth.shape
            depth_r = self._load_right_depth(seq, i) if self.blind_spots else None

            # Depth kept at FULL WIDTH for the blind-spot derivation. Taking
            # the vertical crop here is exact, because occlusion is a per-row
            # property and rows are independent; taking the horizontal one is
            # not, because a pixel's match may land in a column the crop
            # discards, which would read as an occlusion that is really just a
            # window edge. So the labels are built first and cut afterwards.
            depth_fw, depth_r_fw = depth, depth_r
            cw = W

            if self.crop is not None:
                ch, cw = self.crop
                if k == 0:
                    y0 = np.random.randint(0, H - ch + 1) if self.augment else (H - ch) // 2
                    x0 = np.random.randint(0, W - cw + 1) if self.augment else (W - cw) // 2
                depth_fw = depth[y0:y0 + ch]
                depth_r_fw = None if depth_r is None else depth_r[y0:y0 + ch]
                left = left[y0:y0 + ch, x0:x0 + cw]
                right = right[y0:y0 + ch, x0:x0 + cw]
                depth = depth[y0:y0 + ch, x0:x0 + cw]

            disp, valid = self._disp_from_depth(depth, fxb)

            if self.blind_spots:
                blinds.append(self._blind_spot_target(
                    depth_fw, depth_r_fw, fxb, disp, valid, x0, cw))

            left = left.astype(np.float32) / 255.0
            right = right.astype(np.float32) / 255.0
            if self.augment:
                if jitter is None:  # one photometric jitter per window (consistent in time)
                    jitter = (np.random.uniform(0.8, 1.2),          # brightness
                              np.random.uniform(0.8, 1.2),          # contrast
                              np.random.uniform(-0.05, 0.05, (1, 1, 3)))  # color shift
                b, c, shift = jitter
                for img in (left, right):
                    np.multiply(img, b, out=img)
                    np.add((img - 0.5) * c + 0.5, shift, out=img)
                np.clip(left, 0, 1, out=left)
                np.clip(right, 0, 1, out=right)

            # BGR (cv2) -> RGB, HWC -> CHW
            lefts.append(torch.from_numpy(np.ascontiguousarray(left[..., ::-1].transpose(2, 0, 1))))
            rights.append(torch.from_numpy(np.ascontiguousarray(right[..., ::-1].transpose(2, 0, 1))))
            disps.append(torch.from_numpy(disp).unsqueeze(0))
            valids.append(torch.from_numpy(valid.astype(np.float32)).unsqueeze(0))

            if k == 0:
                rels.append(torch.eye(4))
                firsts.append(1.0)
            else:
                T_rel = relative_pose(seq["poses"][idxs[k - 1]], seq["poses"][i])
                rels.append(torch.from_numpy(T_rel.astype(np.float32)))
                firsts.append(0.0)

        sample = {
            "left": torch.stack(lefts),
            "right": torch.stack(rights),
            "disp": torch.stack(disps),
            "valid": torch.stack(valids),
            "rel_pose": torch.stack(rels),
            "first": torch.tensor(firsts, dtype=torch.float32),
            "K": torch.tensor([fx, fy, cx - x0, cy - y0], dtype=torch.float32),
            "fxb": torch.tensor(fxb, dtype=torch.float32),
        }
        if self.blind_spots:
            sample["blind_spot"] = torch.stack(blinds)
        return sample

    def _blind_spot_target(self, depth_fw, depth_r_fw, fxb, disp, valid, x0, cw):
        """(2, h, cw) float32: channel 0 `occluded`, channel 1 `out_of_frame`.

        `depth_fw` / `depth_r_fw` are full width and already cut to the crop's
        rows; `x0`/`cw` are the horizontal window to apply once the labels
        exist. Channel order is fixed here and must match whatever the model
        head and loss assume - see occlusion.py for what each one means and
        for the measured per-environment coverage (6.37% and 3.38% pooled).
        """
        W = depth_fw.shape[1]
        if cw == W:
            # Nothing was cut horizontally, so the labels over the cropped
            # arrays already are the full-width ones and there is nothing to
            # redo. This is the project's actual training geometry (480x640
            # out of TartanAir V2's 640x640), so the exact path above is
            # normally free.
            d, v = disp, valid
        else:
            d, v = self._disp_from_depth(depth_fw, fxb)

        d_r = None
        if depth_r_fw is not None:
            d_r, _ = self._disp_from_depth(depth_r_fw, fxb, clamp_disp=False)

        bs = blind_spot_channels(d, valid=v, disp_right=d_r)
        out = np.stack([bs["occluded"], bs["out_of_frame"]]).astype(np.float32)
        if cw != W:
            out = out[:, :, x0:x0 + cw]
        return torch.from_numpy(np.ascontiguousarray(out))


class AirSimStereoDataset(_StereoSequenceDataset):
    """Sequences recorded by collect_dataset.py under one or more roots.

    `collect_dataset.py` writes one calib.json per sequence with a
    `stereo_pairs` list - one entry per right camera actually configured in
    the settings file it was recorded with (`{"camera", "dir", "baseline_m",
    ...}`, `dir` being that camera's own `right_<baseline_mm>mm/` image
    folder, README Section 2.4) - since `settings_dataset.json` ships four
    right cameras at four different real-rig baselines by default (README
    Section 2.8), not just one.

    `camera` picks which of those recorded baselines this dataset trains or
    evaluates against, matched against either the AirSim camera name
    (`"Camera2"`) or its image folder (`"right_0060mm"`); the default, None,
    takes the first `stereo_pairs` entry, so a single-right-camera recording
    (or a caller that doesn't care) needs no flag at all.
    """

    def __init__(self, roots, camera=None, **kw):
        super().__init__(**kw)
        if isinstance(roots, (str, os.PathLike)):
            roots = [roots]
        seq_dirs = []
        for root in roots:
            root = os.path.expanduser(str(root))
            if os.path.isfile(os.path.join(root, "calib.json")):
                seq_dirs.append(root)  # a single sequence dir was passed
            else:
                seq_dirs += sorted(d for d in glob.glob(os.path.join(root, "*"))
                                   if os.path.isfile(os.path.join(d, "calib.json")))
        if not seq_dirs:
            raise FileNotFoundError(f"No sequences (calib.json) found under {roots}")

        for d in seq_dirs:
            with open(os.path.join(d, "calib.json")) as f:
                calib = json.load(f)
            pair = self._select_stereo_pair(calib, camera, d)
            poses = {}
            with open(os.path.join(d, "poses.csv")) as f:
                for row in csv.DictReader(f):
                    poses[int(row["idx"])] = world_T_optical(
                        [float(row["cam_px"]), float(row["cam_py"]), float(row["cam_pz"])],
                        [float(row["cam_qw"]), float(row["cam_qx"]),
                         float(row["cam_qy"]), float(row["cam_qz"])])
            frames = sorted(int(os.path.splitext(os.path.basename(p))[0])
                            for p in glob.glob(os.path.join(d, "depth", "*.npy")))
            frames = [i for i in frames if i in poses]
            # calib.json's baseline lives inside `pair`, per right camera, not
            # at the top level - flatten the chosen one in so the shared
            # __getitem__ (calib["fx"] * calib["baseline_m"]) can read it the
            # same way it does TartanAir's single-baseline calib dict.
            seq_calib = dict(calib, baseline_m=pair["baseline_m"])
            self.sequences.append({"dir": d, "frames": frames, "calib": seq_calib,
                                   "right_dir": pair["dir"],
                                   "poses": [poses[i] for i in frames]})
        self._build_index()

    @staticmethod
    def _select_stereo_pair(calib, camera, seq_dir):
        pairs = calib.get("stereo_pairs")
        if not pairs:
            raise ValueError(
                f"{seq_dir}/calib.json has no 'stereo_pairs' entries - nothing "
                "to read a right camera/baseline from")
        if camera is None:
            return pairs[0]
        pair = next((p for p in pairs
                    if camera in (p.get("camera"), p.get("dir"))), None)
        if pair is None:
            available = [(p.get("camera"), p.get("dir")) for p in pairs]
            raise ValueError(
                f"--camera {camera!r} not found in {seq_dir}/calib.json; "
                f"available (camera, dir) pairs: {available}")
        return pair

    def _load_frame(self, seq, i):
        name = f"{seq['frames'][i]:06d}"
        left = cv2.imread(os.path.join(seq["dir"], "left", name + ".png"))
        right = cv2.imread(os.path.join(seq["dir"], seq["right_dir"], name + ".png"))
        depth = np.load(os.path.join(seq["dir"], "depth", name + ".npy"))
        return left, right, depth


def read_tartanair_depth(path):
    """TartanAir depth in metres: either a float32 .npy or the lossless
    4-channel PNG that packs the float32 bytes (V2's default download).

    The PNG decode reinterprets the raw uint8 channels as little-endian
    float32, exactly as tartanairpy's own depth_rgba_float32 does - the bytes
    round-trip through cv2 on both the write and the read side, so the
    channels must NOT be reordered to RGBA here.
    """
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"not a 4-channel packed-float32 TartanAir depth PNG: {path}")
    return np.squeeze(np.ascontiguousarray(rgba).view("<f4"), axis=-1).astype(np.float32)


class TartanAirDataset(_StereoSequenceDataset):
    """TartanAir trajectories - both the V1 and V2 layouts (https://tartanair.org/).

    V1 (tartanair_tools, 640x480):
        <Env>/<Easy|Hard>/P000/image_left/000000_left.png
                              /image_right/000000_right.png
                              /depth_left/000000_left_depth.npy
                              /pose_left.txt
    V2 (tartanairpy, 640x640):
        <Env>/Data_<easy|hard>/P000/image_lcam_front/000000.png
                                   /image_rcam_front/000000.png
                                   /depth_lcam_front/000000.npy   (or *_depth.png)
                                   /pose_lcam_front.txt

    Both versions are distortion-free pinhole with fx = fy = 320 (90 deg FOV)
    and a 0.25 m stereo baseline, so fx*baseline = 80 px*m. That is ~3.5x this
    project's own rig, i.e. TartanAir disparities are ~3.5x larger at the same
    depth. `scale` downsamples the images, which scales fx - and therefore
    disparity - linearly, so scale = target_fxb / 80 lines the two up.

    Depth is planar z in metres. Poses are "tx ty tz qx qy qz qw" in NED with
    the camera x=forward, y=right, z=down - what world_T_optical expects.
    """

    CALIB_V1 = {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0, "baseline_m": 0.25}
    CALIB_V2 = {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 320.0, "baseline_m": 0.25}
    RES_V1 = (640, 480)  # (W, H)
    RES_V2 = (640, 640)
    CALIB = CALIB_V1  # backwards-compatible alias

    def __init__(self, roots, camera="front", difficulty=None, envs=None,
                 exclude_envs=None, scale=1.0, **kw):
        """`exclude_envs` drops whole environments before they ever reach
        `environment_split()` (train_tartanair.py) - for an environment
        that must never appear in train or val, e.g. a held-out test
        environment (README Section 2.1/15.3), as opposed to `envs`, which
        instead restricts to only the named environments. Both can be
        combined (`envs` picks a subset, `exclude_envs` then drops some of
        that subset), though the common case uses only one or the other."""
        super().__init__(**kw)
        if isinstance(roots, (str, os.PathLike)):
            roots = [roots]
        keep_envs = set(envs) if envs else None
        drop_envs = set(exclude_envs) if exclude_envs else None

        traj = []
        for root in roots:
            traj += self._find_trajectories(os.path.expanduser(str(root)), camera)
        traj = sorted(set(traj))
        if not traj:
            raise FileNotFoundError(self._missing_data_message(roots, camera))

        for d, ver in traj:
            if difficulty and not self._matches_difficulty(d, difficulty):
                continue
            env = self._env_of(d)
            if keep_envs is not None and env not in keep_envs:
                continue
            if drop_envs is not None and env in drop_envs:
                continue

            if ver == 2:
                dirs = (f"image_lcam_{camera}", f"image_rcam_{camera}",
                        f"depth_lcam_{camera}", f"depth_rcam_{camera}")
                calib, res = dict(self.CALIB_V2), self.RES_V2
            else:
                dirs = ("image_left", "image_right", "depth_left", "depth_right")
                calib, res = dict(self.CALIB_V1), self.RES_V1

            lefts = sorted(glob.glob(os.path.join(d, dirs[0], "*.png")))
            rights = sorted(glob.glob(os.path.join(d, dirs[1], "*.png")))
            depths = (sorted(glob.glob(os.path.join(d, dirs[2], "*.npy")))
                      or sorted(glob.glob(os.path.join(d, dirs[2], "*.png"))))
            poses = self._read_poses(d, camera, ver)
            n = min(len(lefts), len(rights), len(depths), len(poses))
            if n == 0:
                continue

            # The RIGHT camera's depth, which the loader ignored until the
            # blind-spot work needed it. V2 ships it for every trajectory;
            # V1's depth_right is not always part of a download, hence the
            # tolerance for its absence here and the explicit check below.
            rdepths = (sorted(glob.glob(os.path.join(d, dirs[3], "*.npy")))
                       or sorted(glob.glob(os.path.join(d, dirs[3], "*.png"))))
            rdepths = rdepths[:n] if len(rdepths) >= n else None

            size = self._scale_calib(calib, res, scale)
            self.sequences.append({"dir": d, "env": env, "version": ver,
                                   "frames": list(range(n)), "size": size,
                                   "files": (lefts[:n], rights[:n], depths[:n]),
                                   "rdepths": rdepths,
                                   "calib": calib, "poses": poses[:n]})
        if not self.sequences:
            raise FileNotFoundError(
                f"{len(traj)} TartanAir trajectories found under {roots}, but none "
                f"survived the filters (difficulty={difficulty}, envs={envs}).")
        self._check_resolution()
        self._check_right_depth()
        self._build_index()

    def _check_right_depth(self):
        """Fail loudly, before training starts, if blind-spot labels were asked
        for on sequences that cannot produce good ones.

        Deliberately not a warning. The fallback test misses 28.6% of real
        occlusions, so a run that quietly took it would train a detector
        against labels that omit a third of the positives and the shortfall
        would surface as a modelling problem, weeks later, in a number nobody
        could explain.
        """
        if not self.blind_spots or self.allow_warp_fallback:
            return
        missing = [s["dir"] for s in self.sequences if not s.get("rdepths")]
        if missing:
            shown = "\n  ".join(missing[:8])
            more = f"\n  ... and {len(missing) - 8} more" if len(missing) > 8 else ""
            raise FileNotFoundError(
                f"blind_spots=True needs the right camera's depth, and "
                f"{len(missing)} of {len(self.sequences)} trajectories have "
                f"none (expected depth_rcam_<camera>/ beside depth_lcam_<camera>/, "
                f"with at least as many frames):\n  {shown}{more}\n"
                "Download the depth modality for both cameras (see "
                "_missing_data_message for the tartanairpy call, adding "
                "'rcam_front' to camera_name), restrict --envs to the "
                "trajectories that have it, or pass allow_warp_fallback=True "
                "to accept the left-depth-only occlusion test - which "
                "occlusion.py measures as missing 28.6% of "
                "real occlusions.")

    # -- discovery -------------------------------------------------------
    @staticmethod
    def _pose_names(camera, version):
        if version == 1:
            return ["pose_left.txt"]
        # tartanairpy writes pose_lcam_<dir>.txt; some mirrors ship pose_lcam.txt.
        return [f"pose_lcam_{camera}.txt"] + (["pose_lcam.txt"] if camera == "front" else [])

    @classmethod
    def _find_trajectories(cls, root, camera):
        """Walk `root` and return [(trajectory_dir, layout_version), ...]."""
        found = []
        v2_poses = cls._pose_names(camera, 2)
        for d, _sub, files in os.walk(root):
            if (any(p in files for p in v2_poses)
                    and os.path.isdir(os.path.join(d, f"image_lcam_{camera}"))):
                found.append((d, 2))
            elif ("pose_left.txt" in files
                  and os.path.isdir(os.path.join(d, "image_left"))):
                found.append((d, 1))
        return found

    @classmethod
    def _read_poses(cls, d, camera, version):
        path = next((os.path.join(d, n) for n in cls._pose_names(camera, version)
                     if os.path.isfile(os.path.join(d, n))), None)
        poses = []
        with open(path) as f:
            for line in f:
                v = [float(x) for x in line.split()]
                if len(v) != 7:
                    continue
                tx, ty, tz, qx, qy, qz, qw = v
                poses.append(world_T_optical([tx, ty, tz], [qw, qx, qy, qz]))
        return poses

    @staticmethod
    def _env_of(traj_dir):
        """<Env>/<difficulty>/P000 -> "<Env>" (both layouts nest the same way)."""
        return os.path.basename(os.path.dirname(os.path.dirname(traj_dir))) \
            or os.path.basename(os.path.dirname(traj_dir))

    @staticmethod
    def _matches_difficulty(traj_dir, difficulty):
        """Match "easy"/"hard" against V2's Data_easy and V1's Easy."""
        want = difficulty.lower()
        return any(part.lower() in (want, f"data_{want}")
                   for part in traj_dir.split(os.sep))

    @staticmethod
    def _scale_calib(calib, res, scale):
        """Shrink intrinsics in place for a `scale` resize; returns (w, h)."""
        W, H = res
        w, h = max(8, round(W * scale)), max(8, round(H * scale))
        sx, sy = w / W, h / H
        calib["fx"] *= sx
        calib["fy"] *= sy
        calib["cx"] = (calib["cx"] + 0.5) * sx - 0.5
        calib["cy"] = (calib["cy"] + 0.5) * sy - 0.5
        return w, h

    def _check_resolution(self):
        """Intrinsics are hardcoded per layout version, so a trajectory at an
        unexpected resolution would be silently mis-calibrated - fail loudly."""
        seq = self.sequences[0]
        img = cv2.imread(seq["files"][0][0])
        if img is None:
            raise FileNotFoundError(f"cannot read {seq['files'][0][0]}")
        expect = self.RES_V2 if seq["version"] == 2 else self.RES_V1
        if (img.shape[1], img.shape[0]) != expect:
            raise ValueError(
                f"{seq['dir']} is {img.shape[1]}x{img.shape[0]}, but TartanAir "
                f"V{seq['version']} is expected to be {expect[0]}x{expect[1]}; "
                "the hardcoded fx/fy/cx/cy would be wrong for this data.")

    # --------------------------------------------------------------------
    def _load_frame(self, seq, i):
        lefts, rights, depths = seq["files"]
        left = cv2.imread(lefts[i])
        right = cv2.imread(rights[i])
        depth = read_tartanair_depth(depths[i])
        w, h = seq["size"]
        if (depth.shape[1], depth.shape[0]) != (w, h):
            left = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
            # nearest for depth: averaging across a depth edge invents surfaces
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        return left, right, depth

    def _load_right_depth(self, seq, i):
        rdepths = seq.get("rdepths")
        if not rdepths:
            return None
        depth = read_tartanair_depth(rdepths[i])
        w, h = seq["size"]
        if (depth.shape[1], depth.shape[0]) != (w, h):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        return depth

    @staticmethod
    def _missing_data_message(roots, camera):
        return (
            f"No TartanAir trajectories found under {roots}.\n"
            f"Expected a V2 tree (<Env>/Data_easy/P000/pose_lcam_{camera}.txt) or a "
            "V1 tree (<Env>/Easy/P000/pose_left.txt).\nTo fetch V2 data:\n"
            "  pip install tartanair\n"
            "  python -c \"import tartanair as ta; ta.init('<root>'); ta.download("
            "env=['AbandonedFactory'], difficulty=['easy'], modality=['image','depth'], "
            "camera_name=['lcam_front','rcam_front'], unzip=True)\"")


def build_dataset(name, roots, **kw):
    if name == "airsim":
        return AirSimStereoDataset(roots, **kw)
    if name == "tartanair":
        return TartanAirDataset(roots, **kw)
    raise ValueError(f"unknown dataset '{name}'")
