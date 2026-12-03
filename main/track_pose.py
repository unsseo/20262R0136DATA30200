"""
STEP 3: object 6D pose over the whole video with FoundationPose (model-based).

Inputs : metric mesh   outputs/sam3d/<video>/mesh_<frame>_refined_metric.glb (centroid at origin)
         K, depth      outputs/moge/<video>/{intrinsics.json, depth/*.png}
         object masks  outputs/sam3_tracking/<video>/mask_*.png
Initialization: registration on the frame with the largest object mask that the hand does
not touch (--start auto), then tracking forward to the end and backward to frame 0.
FoundationPose's scorer is trained on synthetic data and can pick a wrong (e.g. flipped)
hypothesis, so its top --topk refined hypotheses are re-ranked by our own score:
occlusion-aware silhouette IoU minus a penalty on the median |rendered depth - MoGe depth|. Depth is restricted to a dilated object mask minus the SAM3 hand mask, so the
hand and the table do not pull the refiner. Quality is an occlusion-aware IoU (hand
pixels ignored). When the mask is lost the last pose is kept. Fast motion: when the IoU
drops below --refine-iou the frame is refined again with --refine-iter iterations (kept if
the IoU improves). It is re-registered only when the IoU falls below --reinit-iou or below
--reinit-rel x the median IoU of the last 15 frames (an absolute bar would fire on every
frame for objects whose mesh never reaches it). Recovery candidates must improve IoU
and stay within the rotation and translation limits from the previous frame in tracking order.

Output: outputs/fpose/<video>/poses.npy  (F,4,4) object->camera for the GLB vertices
        outputs/fpose/<video>/track_info.json
Run with .venv-fpose:
  .venv-fpose/bin/python main/track_pose.py --video easy_02
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
FPOSE = ROOT / "submodules" / "FoundationPose"


def project_mask(pts, pose, K, H, W):
    """Silhouette of the posed mesh (point splat of dense surface samples `pts`)."""
    X = pts @ pose[:3, :3].T + pose[:3, 3]
    X = X[X[:, 2] > 1e-3]
    uv = X[:, :2] / X[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
    m = np.zeros((H, W), bool)
    u, v = np.round(uv).astype(int).T
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    m[v[ok], u[ok]] = True
    return ndimage.binary_closing(ndimage.binary_dilation(m, iterations=1), iterations=2)


def iou(a, b, ignore=None):
    if ignore is not None:
        a, b = a & ~ignore, b & ~ignore
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def render_depth(pts, pose, K, H, W):
    """Nearest surface depth per pixel (point splat), inf where empty."""
    X = pts @ pose[:3, :3].T + pose[:3, 3]
    X = X[X[:, 2] > 1e-3]
    uv = np.round(X[:, :2] / X[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    z = np.full((H, W), np.inf)
    np.minimum.at(z, (uv[ok, 1], uv[ok, 0]), X[ok, 2])
    return z


def candidate_score(pts, pose, K, depth, mask, hand, w_depth=0.3, depth_scale=0.05):
    """Own selection score: occlusion-aware silhouette IoU minus a depth-disagreement penalty."""
    H, W = mask.shape
    s_iou = iou(project_mask(pts, pose, K, H, W), mask, hand)
    z = render_depth(pts, pose, K, H, W)
    m = mask & ~hand & np.isfinite(z) & (depth > 0)
    err = float(np.median(np.abs(z[m] - depth[m]))) if m.sum() > 30 else depth_scale
    return s_iou - w_depth * min(err / depth_scale, 1.0), s_iou, err


def select_recovery_candidate(candidates, scores, previous_pose, min_iou, max_deg, max_m):
    """Return the best admissible candidate and its motion from the previous pose."""
    rotations = candidates[:, :3, :3]
    relative = previous_pose[:3, :3].T @ rotations
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    distances = np.linalg.norm(candidates[:, :3, 3] - previous_pose[:3, 3], axis=1)
    eligible = np.flatnonzero(
        (scores[:, 1] > min_iou) & (angles <= max_deg) & (distances <= max_m)
    )
    if not len(eligible):
        return None
    ranking = scores[:, 0] - 0.10 * angles / max_deg - 0.05 * distances / max_m
    best = int(eligible[np.argmax(ranking[eligible])])
    return best, float(angles[best]), float(distances[best])


def untouched_largest_frame(video, F, min_mask, margin=3):
    best, best_px = None, -1
    for t in range(F):
        om = np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / video / f"mask_{t:06d}.png")) > 0
        hp = ROOT / "outputs" / "sam3_hand" / video / f"mask_{t:06d}.png"
        hm = np.array(Image.open(hp)) > 0 if hp.exists() else np.zeros_like(om)
        if om.sum() < min_mask or (ndimage.binary_dilation(hm, iterations=margin) & om).any():
            continue
        if om.sum() > best_px:
            best, best_px = t, int(om.sum())
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--mesh-frame", type=int, default=170)
    p.add_argument("--est-iter", type=int, default=5)
    p.add_argument("--track-iter", type=int, default=2)
    p.add_argument("--mask-dilate", type=int, default=10)
    p.add_argument("--min-mask", type=int, default=300)
    p.add_argument("--reinit-iou", type=float, default=0.5, help="absolute re-registration threshold")
    p.add_argument("--reinit-rel", type=float, default=0.85,
                   help="also re-register below this fraction of the recent median IoU")
    p.add_argument("--reinit-gain", type=float, default=0.05,
                   help="a re-registration must improve the IoU by this much to be kept")
    p.add_argument("--reinit-max-deg", type=float, default=60.0,
                   help="largest recovery rotation from the previous tracked frame, in degrees")
    p.add_argument("--reinit-max-m", type=float, default=0.12,
                   help="largest recovery translation from the previous tracked frame, in meters")
    p.add_argument("--refine-iou", type=float, default=0.75,
                   help="below this IoU the tracked frame is refined again with --refine-iter")
    p.add_argument("--refine-iter", type=int, default=6)
    p.add_argument("--hand-dilate", type=int, default=3)
    p.add_argument("--topk", type=int, default=20, help="registration candidates re-scored")
    p.add_argument("--start", default="auto", help="'auto' (largest untouched object) or a frame index")
    a = p.parse_args()
    if not (0 < a.reinit_max_deg <= 180 and np.isfinite(a.reinit_max_m) and a.reinit_max_m > 0):
        p.error("recovery limits must be positive and the rotation limit must be at most 180 degrees")

    os.chdir(FPOSE)
    sys.path.insert(0, str(FPOSE))
    import nvdiffrast.torch as dr
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, set_seed

    logging.getLogger().setLevel(logging.WARNING)
    set_seed(0)

    mesh_path = ROOT / "outputs" / "sam3d" / a.video / f"mesh_{a.mesh_frame:06d}_refined_metric.glb"
    mesh = trimesh.load(mesh_path, force="mesh")
    surf, _ = trimesh.sample.sample_surface_even(mesh, 20000, seed=0)
    moge = ROOT / "outputs" / "moge" / a.video
    K = np.array(json.loads((moge / "intrinsics.json").read_text())["K"], dtype=np.float64)
    frames = sorted((ROOT / "data" / a.video / "frames").glob("*.jpg"))
    F = len(frames)
    W, H = Image.open(frames[0]).size
    out = ROOT / "outputs" / "fpose" / a.video
    out.mkdir(parents=True, exist_ok=True)

    def load(t):
        rgb = np.array(Image.open(frames[t]).convert("RGB"))
        depth = np.array(Image.open(moge / "depth" / f"{t:06d}.png")).astype(np.float32) / 1000
        mask = np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / a.video / f"mask_{t:06d}.png")) > 0
        roi = ndimage.binary_dilation(mask, iterations=a.mask_dilate) if mask.any() else np.ones_like(mask)
        hp = ROOT / "outputs" / "sam3_hand" / a.video / f"mask_{t:06d}.png"
        hand = np.array(Image.open(hp)) > 0 if hp.exists() else np.zeros_like(mask)
        hand = ndimage.binary_dilation(hand, iterations=a.hand_dilate) & ~mask
        roi &= ~hand
        return rgb, np.where(roi, depth, 0).astype(np.float32), mask, hand

    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                         glctx=dr.RasterizeCudaContext(), debug=0, debug_dir=str(out / "debug"))

    mask_px = [int((np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / a.video
                                        / f"mask_{t:06d}.png")) > 0).sum()) for t in range(F)]
    if a.start == "auto":
        start = untouched_largest_frame(a.video, F, a.min_mask)
        if start is None:
            start = int(np.argmax(mask_px))
    else:
        start = int(a.start)
    reg_log = []

    def register_best(t, rgb, depth, mask, hand, previous_pose=None, min_iou=None):
        """FoundationPose register, then re-rank its refined hypotheses with our own score
        (the synthetic-trained scorer can prefer flipped/symmetric poses on real HOI frames)."""
        est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=a.est_iter)
        tf = est.get_tf_to_centered_mesh()
        n = min(a.topk, len(est.poses))
        cands = np.stack([(est.poses[i] @ tf).data.cpu().numpy() for i in range(n)])
        scored = np.array([candidate_score(surf, c, K, depth, mask, hand) for c in cands])
        motion = {}
        if previous_pose is None:
            best = int(np.argmax(scored[:, 0]))
        else:
            selection = select_recovery_candidate(
                cands, scored, previous_pose, min_iou, a.reinit_max_deg, a.reinit_max_m
            )
            if selection is None:
                reg_log.append({"frame": int(t), "chosen_fp_rank": None,
                                "reason": "no candidate met IoU and motion limits"})
                return None
            best, angle, distance = selection
            motion = {"rotation_step_deg": round(angle, 2), "translation_step_m": round(distance, 4)}
        est.pose_last = est.poses[best].clone()
        reg_log.append({"frame": int(t), "chosen_fp_rank": best, "score": round(scored[best][0], 4),
                        "iou": round(scored[best][1], 4), "depth_err_m": round(scored[best][2], 4),
                        "fp_top1_iou": round(scored[0][1], 4), "fp_top1_depth_err_m": round(scored[0][2], 4),
                        **motion})
        return cands[best]

    poses = np.zeros((F, 4, 4))
    status = [""] * F
    ious = np.zeros(F)

    def run(order):
        for k, t in enumerate(order):
            rgb, depth, mask, hand = load(t)
            if k == 0:
                pose = register_best(t, rgb, depth, mask, hand)
                st = "register"
            elif mask_px[t] < a.min_mask:
                pose, st = poses[order[k - 1]], "hold"  # object not visible: keep last pose
            else:
                pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=a.track_iter)
                st = "track"
                ious[t] = iou(project_mask(surf, pose, K, H, W), mask, hand)
                if ious[t] < a.refine_iou:
                    # fast motion: refine the same frame again, starting from the tracked pose
                    tracked_last = est.pose_last.clone()
                    cand = est.track_one(rgb=rgb, depth=depth, K=K, iteration=a.refine_iter)
                    c_iou = iou(project_mask(surf, cand, K, H, W), mask, hand)
                    if c_iou > ious[t]:
                        pose, ious[t], st = cand, c_iou, "refined"
                    else:
                        est.pose_last = tracked_last
                recent = [ious[q] for q in order[max(0, k - 15):k] if ious[q] > 0]
                level = float(np.median(recent)) if recent else 1.0
                if ious[t] < a.reinit_iou or ious[t] < a.reinit_rel * level:
                    tracked_last = est.pose_last.clone()
                    cand = register_best(t, rgb, depth, mask, hand,
                                         previous_pose=poses[order[k - 1]],
                                         min_iou=ious[t] + a.reinit_gain)
                    if cand is not None:
                        pose, st = cand, "reregister"
                    else:
                        est.pose_last = tracked_last  # keep tracking from the tracked pose
                        st = "track_kept"
            if mask_px[t] >= a.min_mask:
                ious[t] = iou(project_mask(surf, pose, K, H, W), mask, hand)
            poses[t], status[t] = pose, st
            if t % 25 == 0:
                print(f"t={t:4d} {st:10s} iou={ious[t]:.2f} z={pose[2, 3]:.3f}", flush=True)

    run(list(range(start, F)))
    if start > 0:
        run(list(range(start, -1, -1)))  # backward pass for frames before the start

    np.save(out / "poses.npy", poses)
    counts = {s: status.count(s) for s in set(status)}
    info = {"video": a.video, "mesh": str(mesh_path.relative_to(ROOT)), "start_frame": start,
            "registrations": reg_log,
            "status_counts": counts, "iou_mean": float(ious[ious > 0].mean()),
            "iou_p10": float(np.percentile(ious[ious > 0], 10)),
            "low_iou_frames": [int(t) for t in np.where((ious > 0) & (ious < 0.5))[0]][:50],
            "iou": np.round(ious, 3).tolist(), "status": status}
    (out / "track_info.json").write_text(json.dumps(info, indent=1))
    print({k: info[k] for k in ["start_frame", "status_counts", "iou_mean", "iou_p10"]})


if __name__ == "__main__":
    main()
