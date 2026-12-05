"""Package a six-video comparison using RGB-confirmed stationary object prefixes."""

import argparse
import json

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from run_leaderboard_ablations import ROOT, SELECTED, VIDEOS, copy_results, package


def frame_inputs(video, index):
    name = f"{index:06d}"
    rgb = cv2.imread(str(ROOT / f"data/{video}/frames/{name}.jpg"), cv2.IMREAD_GRAYSCALE)
    obj = cv2.imread(str(ROOT / f"outputs/sam3_tracking/{video}/mask_{name}.png"), 0) > 0
    hand = cv2.imread(str(ROOT / f"outputs/sam3_hand/{video}/mask_{name}.png"), 0) > 0
    return rgb, obj, hand


def stationary_prefix(video, frames):
    reference, mask, hand = frame_inputs(video, 0)
    kernel = np.ones((3, 3), np.uint8)
    interior = cv2.erode(mask.astype(np.uint8), kernel) & ~cv2.dilate(hand.astype(np.uint8), kernel)
    points = cv2.goodFeaturesToTrack(reference, 80, 0.01, 3, mask=interior)
    if points is None or len(points) < 12:
        return 0
    for index in range(1, frames):
        rgb, obj, hand = frame_inputs(video, index)
        if (mask & obj).sum() / (mask | obj).sum() < 0.70:
            return index
        next_points, forward, _ = cv2.calcOpticalFlowPyrLK(reference, rgb, points, None)
        if next_points is None:
            return index
        back, backward, _ = cv2.calcOpticalFlowPyrLK(rgb, reference, next_points, None)
        if back is None:
            return index
        xy = np.rint(next_points[:, 0]).astype(int)
        x = np.clip(xy[:, 0], 0, rgb.shape[1] - 1)
        y = np.clip(xy[:, 1], 0, rgb.shape[0] - 1)
        good = (forward[:, 0] > 0) & (backward[:, 0] > 0) & obj[y, x] & ~hand[y, x]
        good &= np.linalg.norm((back - points)[:, 0], axis=1) < 0.75
        if good.sum() < max(8, len(points) // 3):
            return index
        displacement = np.linalg.norm((next_points - points)[good, 0], axis=1)
        if np.quantile(displacement, 0.75) > 0.75:
            return index
    return frames


def rotations_from_6d(values):
    x = values[:, :3] / np.linalg.norm(values[:, :3], axis=1, keepdims=True)
    y = values[:, 3:] - np.sum(values[:, 3:] * x, axis=1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return np.stack((x, y, np.cross(x, y)), axis=1)


def projection_metrics(scene, directions, pixels, rotation, translation, observations):
    rays = np.column_stack((
        np.broadcast_to(-translation @ rotation, directions.shape),
        directions @ rotation,
    )).astype(np.float32)
    depth = scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)["t_hit"].numpy()
    rendered = np.isfinite(depth)
    if rendered[pixels].any():
        # Reject a clipped candidate rather than rewarding overlap inside the crop.
        return np.tile([0.0, 0.1], (len(observations), 1))
    scores = []
    for target, visible, measured in observations:
        overlap = rendered & target & visible
        union = (rendered | target) & visible
        valid_depth = overlap & (measured > 0)
        depth_error = np.median(np.abs(depth[valid_depth] - measured[valid_depth])) if valid_depth.any() else 0.1
        scores.append((overlap.sum() / max(1, union.sum()), depth_error))
    return np.asarray(scores)


def silhouette_score(scene, directions, pixels, rotation, translation, observations):
    metrics = projection_metrics(scene, directions, pixels, rotation, translation, observations)
    return float(np.mean(metrics[:, 0] - 2 * np.minimum(metrics[:, 1], 0.1)))


def choose_pose(video, end, result, rotations, translations, mesh_path, tracking_root, refine=False):
    observations = []
    samples = np.unique(np.linspace(0, end - 1, min(end, 11 if refine else 5), dtype=int))
    masks = [frame_inputs(video, index)[1:] for index in samples]
    yy, xx = np.nonzero(np.logical_or.reduce([obj for obj, _ in masks]))
    width = masks[0][0].shape[1]
    height = masks[0][0].shape[0]
    x0, x1 = max(0, xx.min() - 32), min(width, xx.max() + 33)
    y0, y1 = max(0, yy.min() - 32), min(height, yy.max() + 33)
    crop = np.s_[y0:y1, x0:x1]
    y, x = np.mgrid[y0:y1, x0:x1]
    K = np.asarray(result["intrinsics"])
    directions = np.column_stack(((x.ravel() - K[0, 2]) / K[0, 0],
                                  (y.ravel() - K[1, 2]) / K[1, 1], np.ones(x.size)))
    border = ((x == x0) | (x == x1 - 1) | (y == y0) | (y == y1 - 1)).ravel()
    for index, (obj, hand) in zip(samples, masks):
        measured = cv2.imread(str(ROOT / f"outputs/moge/{video}/depth/{index:06d}.png"), -1)
        observations.append((obj[crop].ravel(), (~hand[crop] | obj[crop]).ravel(),
                             measured[crop].ravel() / 1000))
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    track = np.load(tracking_root / f"outputs/fpose/{video}/poses.npy")
    candidates = [(source, index, r[index], t[index])
                  for source, r, t in (("final", rotations, translations),
                                       ("tracked", track[:, :3, :3], track[:, :3, 3]))
                  for index in range(end)]
    fit = observations[::2] if refine else observations
    boundary = min(end, len(rotations) - 1)
    ranked = []
    for source, index, rotation, translation in candidates:
        score = silhouette_score(scene, directions, border, rotation, translation, fit)
        angle = np.degrees(Rotation.from_matrix(rotation @ rotations[boundary].T).magnitude())
        distance = np.linalg.norm(translation - translations[boundary])
        ranked.append((score - 0.002 * angle - distance, source, index, rotation, translation, score))
    baseline = float(np.mean([silhouette_score(scene, directions, border, rotations[index],
                                                translations[index], [obs])
                              for index, obs in zip(samples, observations)]))
    choice = max(ranked, key=lambda candidate: candidate[0], default=None)
    if not refine or choice is None:
        return choice, baseline, {}
    refined, details = refine_pose(scene, directions, border, fit, observations[1::2], samples, ranked)
    return refined, baseline, details


def refine_pose(scene, directions, border, fit, held_out, samples, ranked):
    from scipy.optimize import minimize

    seeds = []
    for candidate in sorted(ranked, key=lambda item: item[0], reverse=True):
        _, _, _, rotation, translation, _ = candidate
        if any(np.degrees(Rotation.from_matrix(rotation @ item[3].T).magnitude()) < 12
               and np.linalg.norm(translation - item[4]) < 0.015 for item in seeds):
            continue
        seeds.append(candidate)
        if len(seeds) == 4:
            break

    proposals = []
    for seed in seeds:
        _, source, index, rotation, translation, _ = seed

        def transform(delta):
            return Rotation.from_rotvec(delta[:3] * 0.3).as_matrix() @ rotation, translation + delta[3:] * 0.04

        def objective(delta):
            r, t = transform(delta)
            return -silhouette_score(scene, directions, border, r, t, fit)

        optimum = minimize(objective, np.zeros(6), method="Powell",
                           bounds=[(-1.0, 1.0)] * 6, options={"maxfev": 350})
        r, t = transform(optimum.x)
        proposals.extend(((seed[-1], source, index, rotation, translation),
                          (-float(optimum.fun), "refined_" + source, index, r, t)))

    reference = max(ranked, key=lambda item: item[0])
    score, source, index, rotation, translation = max(proposals, key=lambda item: item[0])
    reference_held = silhouette_score(scene, directions, border, reference[3], reference[4], held_out)
    candidate_held = silhouette_score(scene, directions, border, rotation, translation, held_out)
    details = {
        "fit_frames": samples[::2].tolist(),
        "held_out_frames": samples[1::2].tolist(),
        "seed_count": len(seeds),
        "reference_fit_score": reference[-1],
        "candidate_fit_score": score,
        "reference_held_out_score": reference_held,
        "candidate_held_out_score": candidate_held,
    }
    for label, r, t in (("reference", reference[3], reference[4]), ("candidate", rotation, translation)):
        metrics = projection_metrics(scene, directions, border, r, t, held_out)
        details[label + "_held_out_iou"] = float(metrics[:, 0].mean())
        details[label + "_held_out_depth_mm"] = float(metrics[:, 1].mean() * 1000)
    if candidate_held <= reference_held:
        return reference, details
    return (score, source, index, rotation, translation, score), details


def process(video, frames, directory, tracking_root=ROOT, refine=False):
    end = stationary_prefix(video, frames)
    path = directory / "results" / f"{video}.json"
    result = json.loads(path.read_text())
    obj = result["object"]
    rotations = rotations_from_6d(np.asarray(obj["rot6d"]))
    translations = np.asarray(obj["transl"])
    summary = {"stationary_prefix_frames": end, "changed": False}
    if end < 4:
        return summary
    angle = np.degrees(Rotation.from_matrix(rotations[:end] @ rotations[0].T).magnitude()).max()
    travel = np.linalg.norm(translations[:end] - translations[0], axis=1).max()
    summary.update(rotation_drift_deg=float(angle), translation_drift_mm=float(travel * 1000))
    if angle < 10 and travel < 0.02:
        return summary
    choice, baseline, details = choose_pose(
        video, end, result, rotations, translations, path.with_suffix(".glb"), tracking_root, refine
    )
    summary.update(details)
    if choice is None:
        return summary
    _, source, index, rotation, translation, score = choice
    summary.update(anchor_source=source, anchor_frame=index, baseline_score=baseline, anchor_score=score)
    if score <= 0 or score < baseline - 0.02:
        return summary
    obj["rot6d"][:end] = [rotation[:2].ravel().round(5).tolist()] * end
    obj["transl"][:end] = [translation.round(5).tolist()] * end
    # Fade the offset into the moving trajectory so the stationary interval
    # cannot create a one-frame jump at the detection boundary.
    transition = 0
    if end < frames:
        rotation_offset = Rotation.from_matrix(rotation @ rotations[end].T).as_rotvec()
        translation_offset = translation - translations[end]
        angle = np.degrees(np.linalg.norm(rotation_offset))
        distance_mm = np.linalg.norm(translation_offset) * 1000
        taper_frames = int(np.ceil((np.pi / 2) * max(angle / 4, distance_mm / 5)))
        transition = min(max(8, taper_frames), frames - end)
        for offset in range(transition):
            index = end + offset
            weight = 0.5 * (1 + np.cos(np.pi * offset / transition))
            corrected = Rotation.from_rotvec(weight * rotation_offset).as_matrix() @ rotations[index]
            obj["rot6d"][index] = corrected[:2].ravel().round(5).tolist()
            obj["transl"][index] = (translations[index] + weight * translation_offset).round(5).tolist()
    summary["transition_frames"] = transition
    path.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    summary["changed"] = True
    summary["unblended_boundary_rotation_deg"] = float(np.degrees(
        Rotation.from_matrix(rotation @ rotations[min(end, frames - 1)].T).magnitude()))
    summary["unblended_boundary_translation_mm"] = float(
        np.linalg.norm(translation - translations[min(end, frames - 1)]) * 1000)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    case = (ROOT / args.output_dir).resolve()
    case.mkdir(parents=True)
    cv2.setNumThreads(2)
    copy_results(SELECTED, case, VIDEOS)
    summary = {}
    for video, metadata in VIDEOS.items():
        summary[video] = process(video, metadata["frames"], case)
        print(video, summary[video], flush=True)
    (case / "stationary_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    package(case)


if __name__ == "__main__":
    main()
