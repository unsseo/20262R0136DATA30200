"""Evaluate pose smoothing and render matched camera, side, and rear views."""
import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from run_object_score_audit import ROOT, contact, frame_inputs, geodesic, measure, scene, summarize
from mesh_view import look_at, render
from overlay import load_result
from render_views import HAND_RGB, OBJ_RGB, front, hand_faces

BASE = ROOT / "outputs/uniform_multiframe_constrained/results"
ANGLES = [("Left side", -90), ("Right side", 90), ("Rear quarter", 135)]


def smooth_pose(rotation, translation, sigma):
    quaternion = Rotation.from_matrix(rotation).as_quat()
    for i in range(1, len(quaternion)):
        if quaternion[i] @ quaternion[i - 1] < 0:
            quaternion[i] *= -1
    smooth_r = Rotation.from_quat(
        gaussian_filter1d(quaternion, sigma, axis=0, mode="nearest")
    ).as_matrix()
    smooth_t = gaussian_filter1d(translation, sigma, axis=0, mode="nearest")
    # Preserve the relative-rotation reference and fade in the correction.
    weight = np.minimum(1., np.arange(len(rotation)) / 6)
    delta = Rotation.from_matrix(smooth_r @ rotation.transpose(0, 2, 1)).as_rotvec()
    return (Rotation.from_rotvec(delta * weight[:, None]).as_matrix() @ rotation,
            translation + (smooth_t - translation) * weight[:, None])


def motion(rotation, translation):
    rotation_step = geodesic(rotation[1:] @ rotation[:-1].transpose(0, 2, 1))
    depth_step = np.abs(np.diff(translation[:, 2])) * 1000
    return {
        "p95_rotation_step_deg": float(np.percentile(rotation_step, 95)),
        "max_rotation_step_deg": float(rotation_step.max()),
        "p95_depth_step_mm": float(np.percentile(depth_step, 95)),
        "max_depth_step_mm": float(depth_step.max()),
        "largest_rotation_step_frame": int(np.argmax(rotation_step) + 1),
        "largest_depth_step_frame": int(np.argmax(depth_step) + 1),
    }


def compare(video, result):
    model = scene(result)
    rotation, translation = result["R"], result["t"]
    smoothed_r, smoothed_t = smooth_pose(rotation, translation, 2)
    poses = {"baseline": (rotation, translation),
             "rotation_only": (smoothed_r, translation),
             "translation_only": (rotation, smoothed_t),
             "both": (smoothed_r, smoothed_t)}
    frames = np.arange(0, result["F"], 3)
    fit = np.arange(len(frames)) % 2 == 0
    measurements = {name: [] for name in poses}
    interactions = {name: [] for name in poses}
    kernel = np.ones((11, 11), np.uint8)
    for frame in frames:
        observed = frame_inputs(video, frame)
        near_hand = (observed[0] & (cv2.dilate(observed[1].astype("uint8"), kernel) > 0)).any()
        for name, (rotation, translation) in poses.items():
            r, t = rotation[frame], translation[frame]
            measurements[name].append(measure(model, r, t, result["K"], observed))
            if near_hand:
                interactions[name].append(contact(model, result, frame, r, t))
    report = {}
    for name, (rotation, translation) in poses.items():
        rows = np.array(measurements[name])
        delta = rows[:, 0] - np.array(measurements["baseline"])[:, 0]
        change = np.subtract(interactions[name], interactions["baseline"]).reshape(-1, 2)
        report[name] = motion(rotation, translation) | summarize(rows, fit) | {
            "visible_iou_sample_mean": float(rows[:, 0].mean()),
            "visible_iou_worst_frame_delta": float(delta.min()),
            "contact_delta_p90_mm": np.percentile(change, 90, axis=0).tolist() if len(change) else None,
        }
    return poses, report


def render_comparison(path, video, result, poses, center_frame, hand_triangles):
    start, end = max(0, center_frame - 12), min(result["F"], center_frame + 13)
    objects = {name: result["obj_verts"] @ rotation[start:end].transpose(0, 2, 1)
               + translation[start:end, None, :] for name, (rotation, translation) in poses.items()}
    points = np.concatenate([value.reshape(-1, 3) for value in objects.values()]
                            + [result["hand_verts"][start:end].reshape(-1, 3)])
    center = (points.max(0) + points.min(0)) / 2
    size = 208
    scale = .92 * size / (2 * np.linalg.norm(points - center, axis=1).max())
    views = []
    for title, angle in ANGLES:
        azimuth = np.radians(angle)
        views.append((title, look_at([-np.sin(azimuth), 0, np.cos(azimuth)], [0, -1, 0])))
    with imageio.get_writer(path, fps=15, macro_block_size=1,
                            output_params=["-movflags", "+faststart", "-threads", "1"]) as writer:
        for frame in range(start, end):
            src = Image.open(ROOT / "data" / video / "frames" / f"{frame:06d}.jpg").convert("RGB")
            grid = Image.new("RGB", (size * 4, size * 2), "#171a20")
            draw = ImageDraw.Draw(grid)
            for row, (name, vertices) in enumerate(objects.items()):
                meshes = [(vertices[frame - start], result["obj_faces"], OBJ_RGB),
                          (result["hand_verts"][frame], hand_triangles, HAND_RGB)]
                panel = front(src, meshes, result["K"])
                panel.thumbnail((size, size - 21))
                grid.paste(panel, ((size - panel.width) // 2, row * size + 21))
                for column, (title, view) in enumerate(views, 1):
                    grid.paste(render(meshes, view, center, scale, size, ss=1),
                               (column * size, row * size))
                    draw.rectangle((column * size, row * size, (column + 1) * size, row * size + 20),
                                   fill="#171a20")
                    draw.text((column * size + 5, row * size + 4), title, fill="white")
                draw.text((5, row * size + 4), f"{name} | frame {frame}", fill="white")
            writer.append_data(np.asarray(grid))
    return [start, end - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hand_triangles = hand_faces()
    report = {}
    paths = sorted(BASE.glob("*.json"))
    if len(paths) != 6:
        raise ValueError(f"Expected six result files under {BASE}")
    for path in paths:
        video = path.stem
        result = load_result(path)
        poses, report[video] = compare(video, result)
        baseline = report[video]["baseline"]
        selected = {"55.9 baseline": poses["baseline"], "smoothed": poses["both"]}
        for key in ("rotation", "depth"):
            clip = args.output_dir / f"{video}_{key}_side_views.mp4"
            report[video][f"{key}_clip_frames"] = render_comparison(
                clip, video, result, selected, baseline[f"largest_{key}_step_frame"], hand_triangles
            )
        (args.output_dir / "motion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(video, flush=True)


if __name__ == "__main__":
    main()
