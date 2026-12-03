"""
STEP 4: HaPTIC hand reconstruction -> per-frame MANO parameters in the camera frame.

HaPTIC's own demo.py depends on an author-internal MANO path and an unreleased UV
mesh, so this script reuses HaPTIC's detector + model and replaces only the
MANO forward with the course MANO (smplx, use_pca=False, flat_hand_mean=True).

Conventions (checked against HaPTIC / HaMeR code):
* HaPTIC predicts rotation matrices with smplx MANOLayer(pose2rot=False), which
  does NOT add the pose mean -> its rotations are already "flat_hand_mean=True".
* Camera-frame vertices = MANO(pose, betas, transl=0).vertices + full_cam_t
  (OpenCV camera: +x right, +y down, +z forward), so course `transl` = full_cam_t.

Output: outputs/haptic/<video>/hand.npz
Run with .venv-haptic:
  .venv-haptic/bin/python main/run_haptic.py --video easy_02
"""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

# chumpy (needed to read MANO_RIGHT.pkl) uses names removed in newer Python/NumPy.
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
for _n, _v in {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}.items():
    if _n not in np.__dict__:
        setattr(np, _n, _v)

import smplx  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAPTIC = ROOT / "submodules" / "haptic"
# The repo's own checkpoint files are truncated; this is the full one extracted
# from HaPTIC's release.tar.gz (see run notes).
CKPT = HAPTIC / "_extracted" / "output" / "release" / "mix_all" / "checkpoints" / "last.ckpt"
DEVICE = "cuda:0"


def prepare_sequence(video, work_root):
    """HaPTIC writes det/ and det.pkl next to the images: use a symlinked copy."""
    src = ROOT / "data" / video / "frames"
    frames = sorted(src.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(src)
    seq_dir = work_root / "seq" / video
    seq_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        link = seq_dir / f.name
        if not link.exists():
            link.symlink_to(f)
    return seq_dir, len(frames)


def load_intrinsics(path, W, H):
    if path is None:
        f = (W ** 2 + H ** 2) ** 0.5  # HaPTIC default
        return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64), "haptic_default"
    K = np.array(json.loads(Path(path).read_text())["K"], dtype=np.float64)
    return K, str(path)


def boxes_to_seq(video, seq_dir, F, K, infill_seq_info, smooth_bbox):
    """SAM3 hand boxes -> HaPTIC seq_info (right hand)."""
    path = ROOT / "outputs" / "sam3_hand" / video / "boxes.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} (run main/segment_hand.py first)")
    recs = json.loads(path.read_text())["frames"]
    if len(recs) != F:
        raise RuntimeError(f"{path}: {len(recs)} boxes for {F} frames")
    valid = np.array([r["valid"] for r in recs], dtype=np.int64)
    if valid.mean() < 0.5:
        raise RuntimeError(f"hand found in only {valid.mean():.0%} of frames")
    xyxy = np.array([r["box"] if r["valid"] else [0, 0, 0, 0] for r in recs], np.float64)
    wh = xyxy[:, 2:] - xyxy[:, :2]
    seq = {
        "hand_pose": np.zeros([F, 45]), "hand_tsl": np.zeros([F, 3]),
        "cTw": np.tile(np.eye(4)[None], [F, 1, 1]), "is_right": np.ones(F, np.int64),
        "focal": np.tile(K[None, None], [F, 1, 1, 1]).astype(np.float32),
        "center": (xyxy[:, :2] + xyxy[:, 2:]) / 2,
        "scale": wh / 100 * 1.5,  # same box convention as HaPTIC's det_utils
        "img_dir": str(seq_dir.parent),
        "imgname": [f"{seq_dir.name}/{t:06d}.jpg" for t in range(F)],
        "valid": valid, "seq": f"{seq_dir.name}_right",
    }
    infill_seq_info(seq)
    smooth_bbox(seq)
    return seq


@torch.no_grad()
def run(video, intr_path, out_root):
    os.chdir(HAPTIC)  # HaPTIC configs use paths relative to its repo root
    sys.path.insert(0, str(HAPTIC))
    # ViTPose's ViT backbone lives in HaPTIC's bundled mmpose, not in PyPI mmpose.
    sys.path.insert(0, str(HAPTIC / "third-party" / "ViTPose"))
    from demo import get_depth_by_weak2full, integrate_depth, load_haptic_model
    from haptic.datasets.seq2clip import split_to_list_dl
    from haptic.utils.renderer import cam_crop_to_full_w_depth
    from nnutils.det_utils import infill_seq_info, smooth_bbox

    work = out_root / video
    seq_dir, F = prepare_sequence(video, work)

    from PIL import Image
    W, H = Image.open(seq_dir / "000000.jpg").size
    K, k_src = load_intrinsics(intr_path, W, H)

    # 1) hand boxes from SAM3 (main/segment_hand.py), turned into HaPTIC's seq_info
    #    exactly like nnutils.det_utils.parse_det_seq does with ViTPose boxes.
    seq = boxes_to_seq(video, seq_dir, F, K, infill_seq_info, smooth_bbox)

    # 2) HaPTIC (8-frame clips, 1 overlapping frame), same depth chaining as demo.py
    model = load_haptic_model(str(CKPT), DEVICE)
    T = model.cfg.MODEL.NUM_FRAMES
    overlap = 1 if T > 1 else 0
    dl = split_to_list_dl(model.cfg, seq, T, overlap, box_mode="box_size_same",
                          rescale_factor=2)

    rotmats = np.zeros((F, 16, 3, 3), np.float32)
    betas = np.zeros((F, 10), np.float32)
    cam_t = np.zeros((F, 3), np.float32)
    filled = np.zeros(F, bool)
    depth0 = 0
    for b, bs in enumerate(dl):
        bs = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in bs.items()}
        pred = model(bs)
        if b == 0:
            depth0 = get_depth_by_weak2full(pred["pred_cam"][0:1], bs["intr"][0, 0:1],
                                            bs["img_size"][0, 0:1], bs["box_center"][0, 0:1],
                                            bs["box_size"][0, 0:1])
        depth0, pred["pred_depth"] = integrate_depth(depth0, pred)
        Wt, Ht = bs["img_size"][0].split([1, 1], -1)
        full = cam_crop_to_full_w_depth(pred["pred_cam"], bs["intr"][0], Ht.squeeze(-1),
                                        Wt.squeeze(-1), bs["box_center"][0].clone(),
                                        bs["box_size"][0], pred["pred_depth"].squeeze(1))

        go = pred["pred_mano_params"]["global_orient"].reshape(-1, 1, 3, 3)
        hp = pred["pred_mano_params"]["hand_pose"].reshape(-1, 15, 3, 3)
        R = torch.cat([go, hp], 1).float().cpu().numpy()
        be = pred["pred_mano_params"]["betas"].reshape(-1, 10).float().cpu().numpy()
        ct = full.float().cpu().numpy()
        idx = [int(Path(n[0]).name) for n in bs["name"]]  # names are "<video>/000123"
        for j, t in enumerate(idx):
            if b > 0 and j < overlap:
                continue  # first frame of a clip repeats the previous clip's last
            if filled[t] and j > 0 and t == idx[j - 1]:
                continue  # padding at the end of the video
            rotmats[t], betas[t], cam_t[t], filled[t] = R[j], be[j], ct[j], True
        print(f"clip {b + 1}/{len(dl)} frames {idx[0]}-{idx[-1]}", flush=True)

    if not filled.all():
        raise RuntimeError(f"missing frames: {np.where(~filled)[0][:20]}")

    pose = Rotation.from_matrix(rotmats.reshape(-1, 3, 3)).as_rotvec().reshape(F, 48)
    valid = np.asarray(seq["valid"]).astype(bool)  # ViTPose hand detected in this frame
    beta = betas[valid].mean(0) if valid.any() else betas.mean(0)  # one shape per video

    # 3) course MANO forward (README §5.1.1)
    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    pt = torch.as_tensor(pose, dtype=torch.float32)
    out = mano(global_orient=pt[:, :3], hand_pose=pt[:, 3:],
               betas=torch.as_tensor(beta, dtype=torch.float32)[None].expand(F, -1),
               transl=torch.as_tensor(cam_t, dtype=torch.float32))

    np.savez(work / "hand.npz",
             pose=pose.astype(np.float32), betas=beta.astype(np.float32),
             betas_per_frame=betas, transl=cam_t,
             vertices=out.vertices.numpy(), joints=out.joints.numpy(),
             faces=np.asarray(mano.faces, np.int64),
             K=K, valid=valid, box_center=np.asarray(seq["center"], np.float32),
             box_scale=np.asarray(seq["scale"], np.float32))
    info = {"video": video, "frames": F, "intrinsics_source": k_src,
            "valid_ratio": float(valid.mean()), "K": K.round(3).tolist(),
            "transl_z_range": [float(cam_t[:, 2].min()), float(cam_t[:, 2].max())]}
    (work / "hand_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print("Saved:", work / "hand.npz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--intrinsics", default=None,
                   help="JSON with key 'K' (3x3, pixels); default: HaPTIC's sqrt(W^2+H^2) focal")
    a = p.parse_args()
    intr = str(Path(a.intrinsics).resolve()) if a.intrinsics else None  # run() changes cwd
    run(a.video, intr, ROOT / "outputs" / "haptic")


if __name__ == "__main__":
    main()
