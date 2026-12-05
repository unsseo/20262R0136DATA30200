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


def rgb_correspondences(scene, previous, current, previous_pose, K):
    """Track visible image features and intersect their old rays with the mesh."""
    import cv2
    previous_rgb, previous_mask, previous_hand = previous
    current_rgb, current_mask, current_hand = current
    a = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
    interior = ndimage.binary_erosion(previous_mask & ~previous_hand)
    points = cv2.goodFeaturesToTrack(a, 80, 0.01, 3, mask=interior.astype(np.uint8))
    if points is None or len(points) < 8:
        return None
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if moved is None:
        return None
    back, backward, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None)
    if back is None:
        return None
    targets = moved[:, 0]
    x, y = np.round(targets).astype(int).T
    H, W = current_mask.shape
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    safe_x, safe_y = x.clip(0, W - 1), y.clip(0, H - 1)
    good = inside & (forward[:, 0] > 0) & (backward[:, 0] > 0)
    good &= current_mask[safe_y, safe_x] & ~current_hand[safe_y, safe_x]
    good &= np.linalg.norm((back - points)[:, 0], axis=1) <= 0.75
    if good.sum() < 8:
        return None

    import open3d as o3d
    pixels = np.column_stack((points[good, 0], np.ones(good.sum())))
    directions = np.linalg.solve(K, pixels.T).T @ previous_pose[:3, :3]
    origin = -previous_pose[:3, 3] @ previous_pose[:3, :3]
    rays = np.column_stack((np.broadcast_to(origin, directions.shape), directions))
    depth = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
    hits = np.isfinite(depth)
    if hits.sum() < 8:
        return None
    return origin + directions[hits] * depth[hits, None], targets[good][hits]


def rgb_reprojection_error(poses, correspondences, K):
    points, targets = correspondences
    camera = points @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
    pixels = camera @ K.T
    uv = pixels[..., :2] / np.maximum(pixels[..., 2:], 1e-6)
    error = np.linalg.norm(uv - targets, axis=-1)
    error[camera[..., 2] <= 0] = np.inf
    return np.median(error, axis=1)


def rgb_recovery_cost(errors, limit, weight):
    """Keep small reprojection errors free and cap the cost of larger errors."""
    return weight * np.clip((errors - limit) / limit, 0, 1)


def select_recovery_candidate(candidates, scores, previous_pose, min_iou, max_deg, max_m,
                              rgb_ok=True, rgb_cost=0.0):
    """Return the best admissible candidate and its motion from the previous pose."""
    rotations = candidates[:, :3, :3]
    relative = previous_pose[:3, :3].T @ rotations
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    distances = np.linalg.norm(candidates[:, :3, 3] - previous_pose[:3, 3], axis=1)
    eligible = np.flatnonzero(
        (scores[:, 1] > min_iou) & (angles <= max_deg) & (distances <= max_m) & rgb_ok
    )
    if not len(eligible):
        return None
    ranking = scores[:, 0] - 0.10 * angles / max_deg - 0.05 * distances / max_m - rgb_cost
    best = int(eligible[np.argmax(ranking[eligible])])
    return best, float(angles[best]), float(distances[best])


class ColorScorer:
    """Correlation between the mesh vertex colors seen through each pixel and the frame (Lab).

    Silhouette IoU cannot tell apart poses of near-symmetric objects (a box turned about its long
    axis keeps the same outline); the printed texture can. Pixels of the hand are excluded."""

    def __init__(self, mesh, K, stride=2):
        import cv2
        import open3d as o3d
        self.o3d, self.cv2 = o3d, cv2
        self.faces = np.asarray(mesh.faces, dtype=np.uint32)
        rgb = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.uint8)
        self.colors = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
                                 o3d.core.Tensor(self.faces))
        self.K, self.stride = K, stride
        self.vertices = np.asarray(mesh.vertices, dtype=np.float64)
        self.seen = None

    def observe(self, pose, tol=0.003):
        """Keep only vertices visible with this pose: SAM 3D invents the colors of the hidden side."""
        R, t = pose[:3, :3], pose[:3, 3]
        origin = -t @ R
        ray = self.vertices - origin
        dist = np.linalg.norm(ray, axis=1)
        rays = np.column_stack((np.broadcast_to(origin, ray.shape), ray / dist[:, None])).astype(np.float32)
        hit = self.scene.cast_rays(self.o3d.core.Tensor(rays))["t_hit"].numpy()
        self.seen = np.abs(hit - dist) < tol

    def lab(self, rgb):
        return self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2LAB).astype(np.float32)

    def __call__(self, lab, mask, hand, pose, min_pixels=50):
        H, W = mask.shape
        y, x = np.mgrid[0:H:self.stride, 0:W:self.stride]
        keep = (mask & ~hand)[y, x].ravel()
        if keep.sum() < min_pixels:
            return None
        xs, ys = x.ravel()[keep], y.ravel()[keep]
        R, t = pose[:3, :3], pose[:3, 3]
        d = np.column_stack(((xs - self.K[0, 2]) / self.K[0, 0], (ys - self.K[1, 2]) / self.K[1, 1],
                             np.ones(len(xs)))) @ R
        rays = np.column_stack((np.broadcast_to(-t @ R, d.shape), d)).astype(np.float32)
        hit = self.scene.cast_rays(self.o3d.core.Tensor(rays))
        ok = np.isfinite(hit["t_hit"].numpy())
        if self.seen is not None:
            ok[ok] = self.seen[self.faces[hit["primitive_ids"].numpy()[ok]]].all(1)
        if ok.sum() < min_pixels:
            return None
        tri = self.faces[hit["primitive_ids"].numpy()[ok]]
        u, v = hit["primitive_uvs"].numpy()[ok].T
        c = ((1 - u - v)[:, None] * self.colors[tri[:, 0]] + u[:, None] * self.colors[tri[:, 1]]
             + v[:, None] * self.colors[tri[:, 2]])
        o = lab[ys[ok], xs[ok]]
        r = []
        for k in range(3):
            a, b = c[:, k] - c[:, k].mean(), o[:, k] - o[:, k].mean()
            den = np.sqrt((a * a).sum() * (b * b).sum())
            if den > 1e-6:
                r.append(float((a * b).sum() / den))
        return float(np.mean(r)) if r else None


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


def early_registration_frame(video, frame_count, min_mask, margin=3):
    """Return the first frame in three consecutive stable, unoccluded masks."""
    previous = None
    consecutive = 0
    for frame in range(frame_count):
        name = f"mask_{frame:06d}.png"
        obj = np.asarray(Image.open(ROOT / "outputs/sam3_tracking" / video / name)) > 0
        hand = np.asarray(Image.open(ROOT / "outputs/sam3_hand" / video / name)) > 0
        if obj.sum() < min_mask or (ndimage.binary_dilation(hand, iterations=margin) & obj).any():
            previous = None
            consecutive = 0
            continue
        if previous is not None and iou(obj, previous) >= 0.90:
            consecutive += 1
        else:
            consecutive = 1
        if consecutive == 3:
            return frame - consecutive + 1
        previous = obj
    return None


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
    p.add_argument("--start", default="auto",
                   help="'auto' (largest untouched object), 'early' (first stable visible window), or a frame index")
    p.add_argument("--initial-score-window", type=int, default=1,
                   help="score initial pose candidates across this many nearby stable frames")
    p.add_argument("--rgb-recovery", action="store_true",
                   help="reject re-registration candidates inconsistent with tracked RGB features")
    p.add_argument("--rgb-penalty-weight", type=float, default=0.0,
                   help="use a bounded RGB ranking penalty instead of rejection when positive")
    p.add_argument("--color-check-every", type=int, default=0,
                   help="every N tracked frames, compare the tracked pose with fresh registration "
                        "hypotheses by mesh-color agreement (0 = off)")
    p.add_argument("--color-gain", type=float, default=0.25,
                   help="color correlation a hypothesis must add over the tracked pose to replace it")
    p.add_argument("--color-max-deg", type=float, default=120.0,
                   help="largest rotation from the tracked pose for a color-based replacement: a "
                        "near-180 deg jump is a symmetric flip, not motion, and grading is relative "
                        "to the start pose")
    p.add_argument("--color-iou-tol", type=float, default=0.03,
                   help="largest silhouette IoU loss allowed for a color-based replacement")
    a = p.parse_args()
    if not np.isfinite(a.rgb_penalty_weight) or a.rgb_penalty_weight < 0:
        p.error("--rgb-penalty-weight must be finite and nonnegative")
    if a.rgb_penalty_weight and not a.rgb_recovery:
        p.error("--rgb-penalty-weight requires --rgb-recovery")
    if a.initial_score_window < 1:
        p.error("--initial-score-window must be at least 1")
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
    scene = None
    if a.rgb_recovery:
        import open3d as o3d
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)))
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
        hand = ndimage.binary_dilation(hand, iterations=a.hand_dilate)
        ignored = hand & ~mask
        roi &= ~ignored
        return rgb, np.where(roi, depth, 0).astype(np.float32), mask, ignored, hand

    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                         glctx=dr.RasterizeCudaContext(), debug=0, debug_dir=str(out / "debug"))

    mask_px = [int((np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / a.video
                                        / f"mask_{t:06d}.png")) > 0).sum()) for t in range(F)]
    if a.start in ("auto", "early"):
        start = early_registration_frame(a.video, F, a.min_mask, a.hand_dilate) if a.start == "early" else None
        if start is None:
            start = untouched_largest_frame(a.video, F, a.min_mask)
        if start is None:
            start = int(np.argmax(mask_px))
    else:
        start = int(a.start)
    reg_log = []

    def register_best(t, rgb, depth, mask, hand, previous_pose=None, min_iou=None, correspondence=None, tracked_pose=None,
                      raw_hand=None):
        """FoundationPose register, then re-rank its refined hypotheses with our own score
        (the synthetic-trained scorer can prefer flipped/symmetric poses on real HOI frames)."""
        est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=a.est_iter)
        tf = est.get_tf_to_centered_mesh()
        n = min(a.topk, len(est.poses))
        cands = np.stack([(est.poses[i] @ tf).data.cpu().numpy() for i in range(n)])
        scored = np.array([candidate_score(surf, c, K, depth, mask, hand) for c in cands])
        motion = {}
        if previous_pose is None:
            score_sum = scored[:, 0].copy()
            used_frames = [t]
            for other in range(t + 1, min(F, t + a.initial_score_window)):
                _, other_depth, other_mask, other_hand, _ = load(other)
                if iou(mask, other_mask) < 0.90:
                    break
                score_sum += [
                    candidate_score(surf, c, K, other_depth, other_mask, other_hand)[0] for c in cands
                ]
                used_frames.append(other)
            best = int(np.argmax(score_sum))
            motion = {"initial_score_frames": used_frames}
            if scorer is not None:
                # Same color rule as during tracking: a hypothesis with nearly the same silhouette
                # replaces the shape-based choice only when its colors agree clearly better. The
                # mesh comes from this frame, so every visible vertex color was observed here.
                lab = scorer.lab(rgb)
                colors = [scorer(lab, mask, hand if raw_hand is None else raw_hand, c) for c in cands]
                base = colors[best]
                options = [i for i, c in enumerate(colors)
                           if c is not None and base is not None and c >= base + a.color_gain
                           and scored[i, 1] >= scored[best, 1] - a.color_iou_tol]
                motion.update(initial_shape_choice=best,
                              initial_color=None if base is None else round(base, 3))
                if options:
                    best = max(options, key=lambda i: colors[i])
                    motion.update(initial_color_choice=best, initial_color_after=round(colors[best], 3))
        else:
            rgb_ok = True
            rgb_cost = np.zeros(len(cands))
            if correspondence is not None:
                errors = rgb_reprojection_error(cands, correspondence, K)
                tracked_error = float(rgb_reprojection_error(tracked_pose[None], correspondence, K)[0])
                limit = max(3.0, tracked_error + 1.0) if np.isfinite(tracked_error) else 3.0
                over_limit = errors > limit
                if a.rgb_penalty_weight:
                    rgb_cost = rgb_recovery_cost(errors, limit, a.rgb_penalty_weight)
                else:
                    rgb_ok = ~over_limit
                motion.update(rgb_matches=len(correspondence[0]), rgb_limit_px=round(limit, 2),
                              rgb_over_limit=int(over_limit.sum()),
                              rgb_rejected=0 if a.rgb_penalty_weight else int(over_limit.sum()))
            selection = select_recovery_candidate(
                cands, scored, previous_pose, min_iou, a.reinit_max_deg, a.reinit_max_m, rgb_ok, rgb_cost
            )
            if selection is None:
                reg_log.append({"frame": int(t), "chosen_fp_rank": None,
                                "reason": "no candidate met recovery thresholds", **motion})
                return None
            best, angle, distance = selection
            motion.update(rotation_step_deg=round(angle, 2), translation_step_m=round(distance, 4))
            if correspondence is not None:
                error = float(errors[best])
                motion.update(rgb_error_px=round(error, 2) if np.isfinite(error) else None,
                              rgb_score_penalty=round(float(rgb_cost[best]), 4))
        est.pose_last = est.poses[best].clone()
        reg_log.append({"frame": int(t), "chosen_fp_rank": best, "score": round(scored[best][0], 4),
                        "iou": round(scored[best][1], 4), "depth_err_m": round(scored[best][2], 4),
                        "fp_top1_iou": round(scored[0][1], 4), "fp_top1_depth_err_m": round(scored[0][2], 4),
                        **motion})
        return cands[best]

    scorer = ColorScorer(mesh, K) if a.color_check_every > 0 else None
    color_log = []

    def color_check(t, rgb, depth, mask, hand, pose, tracked_iou):
        """Replace a tracked pose by a registration hypothesis whose mesh colors agree clearly better."""
        lab = scorer.lab(rgb)
        base = scorer(lab, mask, hand, pose)
        if base is None:
            return None
        tracked_last = est.pose_last.clone()
        est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=a.est_iter)
        tf = est.get_tf_to_centered_mesh()
        n = min(a.topk, len(est.poses))
        cands = np.stack([(est.poses[i] @ tf).data.cpu().numpy() for i in range(n)])
        best = None
        for i, c in enumerate(cands):
            rel = pose[:3, :3].T @ c[:3, :3]
            if np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))) > a.color_max_deg:
                continue
            c_iou = iou(project_mask(surf, c, K, H, W), mask, hand)
            if c_iou < tracked_iou - a.color_iou_tol:
                continue
            color = scorer(lab, mask, hand, c)
            if color is not None and color >= base + a.color_gain and (best is None or color > best[1]):
                best = (i, color, c_iou)
        entry = {"frame": int(t), "tracked_color": round(base, 3), "tracked_iou": round(tracked_iou, 3)}
        if best is None:
            est.pose_last = tracked_last
            color_log.append({**entry, "replaced": False})
            return None
        i, color, c_iou = best
        rel = pose[:3, :3].T @ cands[i][:3, :3]
        angle = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
        est.pose_last = est.poses[i].clone()
        color_log.append({**entry, "replaced": True, "color": round(color, 3), "iou": round(c_iou, 3),
                          "rotation_change_deg": round(angle, 1)})
        return cands[i]

    poses = np.zeros((F, 4, 4))
    status = [""] * F
    ious = np.zeros(F)

    def run(order):
        for k, t in enumerate(order):
            rgb, depth, mask, hand, raw_hand = load(t)
            observation = (rgb, mask, raw_hand)
            if k == 0:
                pose = register_best(t, rgb, depth, mask, hand, raw_hand=raw_hand)
                st = "register"
                if scorer is not None and scorer.seen is None:
                    scorer.observe(pose)  # colors are trusted only on the side seen at the start frame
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
                    old_pose = poses[order[k - 1]]
                    correspondence = None if scene is None else rgb_correspondences(
                        scene, previous_observation, observation, old_pose, K
                    )
                    cand = register_best(t, rgb, depth, mask, hand, previous_pose=old_pose,
                                         min_iou=ious[t] + a.reinit_gain,
                                         correspondence=correspondence, tracked_pose=pose)
                    if cand is not None:
                        pose, st = cand, "reregister"
                    else:
                        est.pose_last = tracked_last  # keep tracking from the tracked pose
                        st = "track_kept"
                if scorer is not None and st != "reregister" and k % a.color_check_every == 0:
                    cand = color_check(t, rgb, depth, mask, raw_hand, pose, ious[t])
                    if cand is not None:
                        pose, st = cand, "color_reregister"
            if mask_px[t] >= a.min_mask:
                ious[t] = iou(project_mask(surf, pose, K, H, W), mask, hand)
            poses[t], status[t] = pose, st
            previous_observation = observation
            if t % 25 == 0:
                print(f"t={t:4d} {st:10s} iou={ious[t]:.2f} z={pose[2, 3]:.3f}", flush=True)

    run(list(range(start, F)))
    if start > 0:
        run(list(range(start, -1, -1)))  # backward pass for frames before the start

    np.save(out / "poses.npy", poses)
    counts = {s: status.count(s) for s in set(status)}
    info = {"video": a.video, "mesh": str(mesh_path.relative_to(ROOT)), "start_frame": start, "start_mode": a.start,
            "registrations": reg_log, "rgb_recovery": a.rgb_recovery,
            "rgb_penalty_weight": a.rgb_penalty_weight,
            "color_check_every": a.color_check_every, "color_gain": a.color_gain,
            "color_max_deg": a.color_max_deg,
            "color_iou_tol": a.color_iou_tol, "color_checks": color_log,
            "status_counts": counts, "iou_mean": float(ious[ious > 0].mean()),
            "iou_p10": float(np.percentile(ious[ious > 0], 10)),
            "low_iou_frames": [int(t) for t in np.where((ious > 0) & (ious < 0.5))[0]][:50],
            "iou": np.round(ious, 3).tolist(), "status": status}
    (out / "track_info.json").write_text(json.dumps(info, indent=1))
    print({k: info[k] for k in ["start_frame", "status_counts", "iou_mean", "iou_p10"]})


if __name__ == "__main__":
    main()
