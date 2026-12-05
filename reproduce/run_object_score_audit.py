"""Compare cached submissions and isolate depth scale and short pose jumps."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from overlay import load_result

PACKAGES = {
    "55.9": "outputs/uniform_multiframe_constrained/results.zip",
    "before_refit": "outputs/uniform_rate_limited_joint_depth/results.zip",
    "early_mesh": "outputs/uniform_early_mesh/results.zip",
    "legacy_55.2": "submissions/legacy/results.zip",
}


def scene(result):
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(result["obj_verts"]),
        o3d.utility.Vector3iVector(result["obj_faces"]),
    )
    model = o3d.t.geometry.RaycastingScene(nthreads=2)
    model.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return model


def frame_inputs(video, frame):
    outputs = ROOT / "outputs"
    name = f"mask_{frame:06d}.png"
    obj = cv2.imread(str(outputs / "sam3_tracking" / video / name), 0) > 0
    hand = cv2.imread(str(outputs / "sam3_hand" / video / name), 0) > 0
    depth = cv2.imread(str(outputs / "moge" / video / "depth" / f"{frame:06d}.png"), -1)
    return obj, hand, depth


def measure(model, rotation, translation, intrinsics, observation):
    obj, hand, observed = observation
    y, x = np.mgrid[1:obj.shape[0]:4, 1:obj.shape[1]:4]
    target = obj[y, x].ravel()
    visible = (~hand[y, x] | obj[y, x]).ravel()
    observed = observed[y, x].ravel()
    k = intrinsics
    directions = np.column_stack(((x.ravel() - k[0, 2]) / k[0, 0],
                                  (y.ravel() - k[1, 2]) / k[1, 1], np.ones(x.size)))
    rays = np.column_stack((np.broadcast_to(-translation @ rotation, directions.shape),
                            directions @ rotation))
    predicted = model.cast_rays(o3d.core.Tensor(rays.astype("f")), nthreads=2)["t_hit"].numpy()
    rendered = np.isfinite(predicted)
    overlap = rendered & target & visible
    iou = overlap.sum() / max(1, ((rendered | target) & visible).sum())
    depth_pixels = overlap & (observed > 0)
    if depth_pixels.sum() < 12:
        return iou, np.nan, np.nan
    return iou, np.median(predicted[depth_pixels]) * 1000, np.median(observed[depth_pixels])


def contact(model, result, frame, rotation, translation, scale=1):
    hand_local = (result["hand_verts"][frame] - translation) @ rotation / scale
    distance = model.compute_signed_distance(
        o3d.core.Tensor(hand_local.astype("f")), nthreads=2
    ).numpy() * 1000 * scale
    return np.sort(np.abs(distance))[:20].mean(), max(0., -distance.min())


def p90_centered(residual, center):
    return float(np.nanpercentile(np.abs(residual - center), 90))


def summarize(rows, fit, scale=1):
    residual = scale * rows[:, 1] - rows[:, 2]
    center = np.nanmean(residual[fit])
    held = ~fit
    return {
        "held_visible_iou": float(rows[held, 0].mean()),
        "held_depth_p90_mm": p90_centered(residual[held], center),
        "held_valid_depth_frames": int(np.isfinite(residual[held]).sum()),
        "fit_constant_depth_offset_mm": float(center),
    }


def geodesic(matrix):
    return Rotation.from_matrix(matrix).magnitude() * 180 / np.pi


def jump_proposal(rotation, translation):
    """Replace isolated reversals with the interpolation of their neighbors."""
    midpoint = Rotation.from_rotvec(
        .5 * Rotation.from_matrix(rotation[2:] @ rotation[:-2].transpose(0, 2, 1)).as_rotvec()
    ).as_matrix() @ rotation[:-2]
    neighbor_gap = geodesic(rotation[2:] @ rotation[:-2].transpose(0, 2, 1))
    deviation = geodesic(rotation[1:-1] @ midpoint.transpose(0, 2, 1))
    indices = np.flatnonzero((deviation >= 8) & (neighbor_gap <= 6)) + 1
    return indices, midpoint, (translation[:-2] + translation[2:]) / 2


def audit(paths, video):
    results = {name: load_result(path / f"{video}.json") for name, path in paths.items()}
    baseline = results["55.9"]
    models = {name: scene(result) for name, result in results.items()}
    if any(result["F"] != baseline["F"] for result in results.values()):
        raise ValueError(f"Frame count mismatch for {video}")
    frames = np.arange(0, baseline["F"], 3)
    fit = np.arange(len(frames)) % 2 == 0
    rows = {name: [] for name in results}
    for frame in frames:
        observation = frame_inputs(video, frame)
        for name, result in results.items():
            rows[name].append(measure(models[name], result["R"][frame], result["t"][frame],
                                      result["K"], observation))
    comparisons = {}
    for name, result in results.items():
        rotation = result["R"]
        steps = geodesic(rotation[1:] @ rotation[:-1].transpose(0, 2, 1))
        comparisons[name] = summarize(np.asarray(rows[name]), fit)
        comparisons[name].update({
            "mesh_extents_mm": (np.ptp(result["obj_verts"], axis=0) * 1000).tolist(),
            "rotation_step_p95_deg": float(np.percentile(steps, 95)),
            "largest_steps_into_frames": [[int(i + 1), float(steps[i])]
                                           for i in np.argsort(steps)[-5:][::-1]],
        })
    base_rows = np.asarray(rows["55.9"])
    usable = fit & np.isfinite(base_rows[:, 1]) & (base_rows[:, 0] >= .60)
    # Scaling both the mesh and its translation preserves the perspective projection.
    scales = np.array([1., .95, 1.05, .90, 1.10, .85, 1.15])
    scale = 1.
    if usable.sum() >= 10:
        errors = [factor * base_rows[usable, 1] - base_rows[usable, 2] for factor in scales]
        scale = float(scales[np.argmin([np.mean(abs(e - e.mean())) for e in errors])])
    held_metrics = summarize(base_rows, fit, scale)
    model = models["55.9"]
    contact_changes = []
    for frame in frames[~fit]:
        rotation, translation = baseline["R"][frame], baseline["t"][frame]
        before = contact(model, baseline, frame, rotation, translation)
        after = contact(model, baseline, frame, rotation, translation * scale, scale)
        contact_changes.append(np.subtract(after, before))
    held_metrics.update({
        "selected_scale": scale,
        "held_contact_gap_change_p90_mm": float(np.percentile(np.asarray(contact_changes)[:, 0], 90)),
        "held_penetration_change_p90_mm": float(np.percentile(np.asarray(contact_changes)[:, 1], 90)),
    })
    rotation, translation = baseline["R"], baseline["t"]
    indices, mid_rotation, mid_translation = jump_proposal(rotation, translation)
    jump_results = []
    for frame in indices:
        observation = frame_inputs(video, frame)
        before = measure(model, rotation[frame], translation[frame], baseline["K"], observation)
        after = measure(model, mid_rotation[frame - 1], mid_translation[frame - 1],
                        baseline["K"], observation)
        gap, penetration = np.subtract(
            contact(model, baseline, frame, mid_rotation[frame - 1], mid_translation[frame - 1]),
            contact(model, baseline, frame, rotation[frame], translation[frame]),
        )
        jump_results.append({
            "frame": int(frame), "iou_before": float(before[0]), "iou_after": float(after[0]),
            "contact_gap_change_mm": float(gap), "penetration_change_mm": float(penetration),
            "passes": bool(after[0] >= before[0] + .015 and gap <= .5 and penetration <= .5),
        })
    return {"frames": baseline["F"], "package_comparison": comparisons,
            "scale_ablation": held_metrics, "short_jump_ablation": jump_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with TemporaryDirectory() as temporary:
        paths = {name: Path(temporary) / name for name in PACKAGES}
        for name, archive in PACKAGES.items():
            with ZipFile(ROOT / archive) as package:
                package.extractall(paths[name])
        videos = json.loads((ROOT / "reproduce/videos.json").read_text())
        videos = sorted(path.stem for path in paths["55.9"].glob("*.json") if path.stem in videos)
        if len(videos) != 6:
            raise ValueError(f"Expected six videos, found {videos}")
        report = {}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for video in videos:
            report[video] = audit(paths, video)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(video, flush=True)


if __name__ == "__main__":
    main()
