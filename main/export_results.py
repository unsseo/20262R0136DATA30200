"""
STEP 6-7: hand-object integration and the submission files (README §5).

* Camera frame: OpenCV, meters, K from MoGe-2 (HaPTIC was run with the same K).
* Optional (--hand-align / --object-align, off by default) depth alignment to MoGe-2.
  Hand: HaPTIC and MoGe-2 estimate depth independently, so the hand is
  moved along the camera ray through its wrist so that its visible vertices agree with
  the MoGe-2 depth under the SAM3 hand mask (per-frame ratio, median-smoothed in time).
  This keeps the 2D alignment and the real hand size; only the depth changes.
  Object: likewise, the object is moved along the camera ray through its
  centroid so that its rendered visible surface matches the MoGe-2 depth on the SAM3 object
  mask (hand pixels excluded); per-frame median offset, smoothed in time. FoundationPose
  poses refer to the centered metric GLB, so rotations are written as-is.

Output: results/<video>.json, results/<video>.glb, outputs/export/<video>_hand_align.json
Run with .venv-haptic:
  .venv-haptic/bin/python main/export_results.py --video easy_02
"""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
for _n, _v in {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}.items():
    if _n not in np.__dict__:
        setattr(np, _n, _v)

import smplx  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def mano_forward(mano, pose, betas, transl):
    pose = torch.as_tensor(pose, dtype=torch.float32)
    out = mano(global_orient=pose[:, :3], hand_pose=pose[:, 3:],
               betas=torch.as_tensor(betas, dtype=torch.float32)[None].expand(len(pose), -1),
               transl=torch.as_tensor(transl, dtype=torch.float32))
    return out.vertices.detach().numpy(), out.joints.detach().numpy()


def hand_depth_ratio(video, V, faces, K, window):
    """Per-frame MoGe depth / hand depth on visible hand vertices inside the hand mask."""
    F = len(V)
    ratios = np.full(F, np.nan)
    for t in range(F):
        hm = np.array(Image.open(ROOT / "outputs" / "sam3_hand" / video / f"mask_{t:06d}.png")) > 0
        hm = ndimage.binary_erosion(hm, iterations=3)
        if hm.sum() < 50:
            continue
        D = np.array(Image.open(ROOT / "outputs" / "moge" / video / "depth" / f"{t:06d}.png")) / 1000.0
        mesh = trimesh.Trimesh(V[t], faces, process=False)
        front = (mesh.vertex_normals * -V[t] / np.linalg.norm(V[t], axis=1, keepdims=True)).sum(1) > 0.2
        X = V[t][front]
        uv = np.round(X[:, :2] / X[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]).astype(int)
        H, W = hm.shape
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv, X = uv[ok], X[ok]
        inside = hm[uv[:, 1], uv[:, 0]] & (D[uv[:, 1], uv[:, 0]] > 0)
        if inside.sum() < 20:
            continue
        ratios[t] = np.median(D[uv[inside, 1], uv[inside, 0]] / X[inside, 2])
    valid = np.isfinite(ratios)
    if not valid.any():
        return np.ones(F), ratios
    filled = np.interp(np.arange(F), np.where(valid)[0], ratios[valid])
    return smooth_series(ratios, window), ratios


def smooth_series(x, window):
    valid = np.isfinite(x)
    if not valid.any():
        return np.zeros_like(x)
    filled = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
    sm = ndimage.median_filter(filled, size=window, mode="nearest")
    return ndimage.uniform_filter1d(sm, size=max(3, window // 3), mode="nearest")


def object_depth_offset(video, mesh, poses, K, window, n_samples=20000):
    """Per-frame MoGe depth minus rendered object surface depth (visible, non-hand pixels)."""
    pts, _ = trimesh.sample.sample_surface_even(mesh, n_samples, seed=0)
    F = len(poses)
    off = np.full(F, np.nan)
    for t in range(F):
        om = np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / video / f"mask_{t:06d}.png")) > 0
        if om.sum() < 300:
            continue
        hm = np.array(Image.open(ROOT / "outputs" / "sam3_hand" / video / f"mask_{t:06d}.png")) > 0
        D = np.array(Image.open(ROOT / "outputs" / "moge" / video / "depth" / f"{t:06d}.png")) / 1000.0
        H, W = D.shape
        X = pts @ poses[t, :3, :3].T + poses[t, :3, 3]
        uv = np.round(X[:, :2] / X[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (X[:, 2] > 0)
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (uv[ok, 1], uv[ok, 0]), X[ok, 2])
        m = ndimage.binary_erosion(om, iterations=2) & ~hm & np.isfinite(zbuf) & (D > 0)
        if m.sum() >= 50:
            off[t] = np.median(D[m] - zbuf[m])
    return smooth_series(off, window), off


def smooth_hand(pose, transl, sigma_pose, sigma_transl):
    """Temporal Gaussian smoothing: translation directly, rotations as matrices
    (weighted mean, projected back to SO(3) with SVD). Removes clip-boundary jitter."""
    from scipy.spatial.transform import Rotation
    F = len(pose)
    transl = ndimage.gaussian_filter1d(transl, sigma_transl, axis=0, mode="nearest")
    if sigma_pose <= 0:
        return pose, transl
    Rm = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(F, 16, 3, 3)
    Rs = ndimage.gaussian_filter1d(Rm, sigma_pose, axis=0, mode="nearest")
    U, _, Vt = np.linalg.svd(Rs)
    D = np.ones((F, 16, 3))
    D[..., 2] = np.sign(np.linalg.det(U @ Vt))
    Rp = (U * D[..., None, :]) @ Vt
    return Rotation.from_matrix(Rp.reshape(-1, 3, 3)).as_rotvec().reshape(F, 48), transl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--mesh-frame", type=int, default=170)
    p.add_argument("--align-window", type=int, default=31)
    # Off by default: on easy_02, aligning to MoGe-2 moved hand and object apart while the
    # hand holds the racket (MoGe depth is biased on the lifted thin object / the hand).
    p.add_argument("--hand-align", action="store_true", help="align hand depth to MoGe-2")
    p.add_argument("--object-align", action="store_true", help="align object depth to MoGe-2")
    p.add_argument("--sigma-pose", type=float, default=1.5, help="frames")
    p.add_argument("--sigma-transl", type=float, default=2.0, help="frames")
    a = p.parse_args()
    vid = a.video

    hand = np.load(ROOT / "outputs" / "haptic" / vid / "hand.npz")
    K = np.array(json.loads((ROOT / "outputs" / "moge" / vid / "intrinsics.json").read_text())["K"])
    if not np.allclose(hand["K"], K, atol=1e-2):
        raise RuntimeError("HaPTIC was run with different intrinsics; rerun run_haptic.py --intrinsics")
    poses = np.load(ROOT / "outputs" / "fpose" / vid / "poses.npy")
    mesh = trimesh.load(ROOT / "outputs" / "sam3d" / vid / f"mesh_{a.mesh_frame:06d}_refined_metric.glb",
                        force="mesh")
    frames = sorted((ROOT / "data" / vid / "frames").glob("*.jpg"))
    F = len(frames)
    assert len(hand["pose"]) == F == len(poses), "frame count mismatch"

    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    pose, betas, transl = hand["pose"].astype(np.float64), hand["betas"], hand["transl"].astype(np.float64)
    pose, transl = smooth_hand(pose, transl, a.sigma_pose, a.sigma_transl)
    V, J = mano_forward(mano, pose, betas, transl)

    # hand depth alignment along the ray through the wrist
    k = np.ones(F)
    raw = np.full(F, np.nan)
    if a.hand_align:
        k, raw = hand_depth_ratio(vid, V, np.asarray(mano.faces), K, a.align_window)
        wrist = J[:, 0]
        transl = transl + (k[:, None] - 1) * wrist  # move along the ray through the wrist
        V, J = mano_forward(mano, pose, betas, transl)

    # object: mesh centered (area-weighted centroid) -> poses already refer to it
    c = mesh.centroid
    if np.abs(c).max() > 1e-6:
        mesh.vertices -= c
        poses[:, :3, 3] += np.einsum("fij,j->fi", poses[:, :3, :3], c)
    obj_off, obj_off_raw = np.zeros(F), np.full(F, np.nan)
    if a.object_align:
        obj_off, obj_off_raw = object_depth_offset(vid, mesh, poses, K, a.align_window)
        z = poses[:, 2, 3]
        poses[:, :3, 3] *= ((z + obj_off) / z)[:, None]  # along the ray through the centroid
    R, t_obj = poses[:, :3, :3], poses[:, :3, 3]
    rot6d = R[:, :2, :].reshape(F, 6)

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    mesh.export(res / f"{vid}.glb")
    r = lambda x: np.round(np.asarray(x, dtype=np.float64), 5).tolist()  # noqa: E731
    sub = {
        "format_version": "1.0", "video_id": vid, "num_frames": F, "intrinsics": r(K),
        "mano": {"pose": r(pose), "transl": r(transl), "betas": r(betas), "vertices": r(V), "joints": r(J)},
        "object": {"mesh": f"{vid}.glb", "rot6d": r(rot6d), "transl": r(t_obj)},
    }
    with open(res / f"{vid}.json", "w") as f:
        json.dump(sub, f, separators=(",", ":"), allow_nan=False)

    exp = ROOT / "outputs" / "export"
    exp.mkdir(parents=True, exist_ok=True)
    (exp / f"{vid}_hand_align.json").write_text(json.dumps({
        "ratio_raw": [None if not np.isfinite(x) else round(float(x), 4) for x in raw],
        "ratio_smooth": np.round(k, 4).tolist(),
        "ratio_median": float(np.nanmedian(raw)) if np.isfinite(raw).any() else None,
        "object_offset_raw_m": [None if not np.isfinite(x) else round(float(x), 4) for x in obj_off_raw],
        "object_offset_smooth_m": np.round(obj_off, 4).tolist()}, indent=1))
    if a.object_align:
        print(f"object depth offset median {np.nanmedian(obj_off_raw) * 1000:.1f} mm  "
              f"smooth range [{obj_off.min() * 1000:.1f}, {obj_off.max() * 1000:.1f}] mm")
    if a.hand_align:
        print(f"hand depth ratio median {np.nanmedian(raw):.3f}  smooth range [{k.min():.3f}, {k.max():.3f}]")
    print("Saved:", res / f"{vid}.json", res / f"{vid}.glb")


if __name__ == "__main__":
    main()
