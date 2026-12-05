"""Validate rendered motion against forward-backward RGB feature tracks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from run_object_motion_ablation import BASE, smooth_pose
from run_object_score_audit import ROOT, geodesic, scene
from overlay import load_result, project


def tracks(video, frame):
    source = ROOT / "data" / video / "frames"
    outputs = ROOT / "outputs"
    names = [f"{i:06d}" for i in (frame, frame + 1)]
    images = [cv2.imread(str(source / f"{name}.jpg"), 0) for name in names]
    masks = []
    kernel = np.ones((7, 7), np.uint8)
    for name in names:
        obj = cv2.imread(str(outputs / "sam3_tracking" / video / f"mask_{name}.png"), 0)
        hand = cv2.imread(str(outputs / "sam3_hand" / video / f"mask_{name}.png"), 0)
        masks.append((cv2.erode(obj, kernel) > 0) & (cv2.dilate(hand, kernel) == 0))
    start = cv2.goodFeaturesToTrack(images[0], 60, .02, 5, mask=masks[0].astype("uint8"))
    empty = np.empty((0, 2))
    if start is None:
        return empty, empty
    end, ok1, _ = cv2.calcOpticalFlowPyrLK(*images, start, None)
    if end is None:
        return empty, empty
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(*images[::-1], end, None)
    if back is None:
        return empty, empty
    xy = np.rint(end[:, 0]).astype(int)
    h, w = images[1].shape
    valid = ok1.ravel().astype(bool) & ok2.ravel().astype(bool)
    valid &= np.linalg.norm((start - back)[:, 0], axis=1) < 1.
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    i = np.flatnonzero(valid)
    i = i[masks[1][xy[i, 1], xy[i, 0]]]
    return start[i, 0], end[i, 0]


def surface_tracks(video, frame, model, rotation, translation, inverse_intrinsics):
    start, end = tracks(video, frame)
    if len(start) < 5:
        return None
    rays = np.column_stack((start, np.ones(len(start)))) @ inverse_intrinsics.T
    local_rays = np.column_stack((np.broadcast_to(-translation @ rotation, rays.shape),
                                  rays @ rotation))
    depth = model.cast_rays(o3d.core.Tensor(local_rays.astype("f")), nthreads=2)["t_hit"].numpy()
    keep = np.isfinite(depth)
    if keep.sum() < 5:
        return None
    points = (rays[keep] * depth[keep, None] - translation) @ rotation
    return points, end[keep] - start[keep]


def flow_error(track, frame, rotation, translation, intrinsics):
    points, observed = track
    uv0, _ = project(points @ rotation[frame].T + translation[frame], intrinsics)
    uv1, _ = project(points @ rotation[frame + 1].T + translation[frame + 1], intrinsics)
    return float(np.median(np.linalg.norm(uv1 - uv0 - observed, axis=1)))


def check(path):
    video = path.stem
    result = load_result(path)
    rotation, translation, k = result["R"], result["t"], result["K"]
    smoothed_r, smoothed_t = smooth_pose(rotation, translation, 2)
    model = scene(result)
    speed = geodesic(rotation[1:] @ rotation[:-1].transpose(0, 2, 1))
    depth_speed = np.abs(np.diff(translation[:, 2])) * 1000
    inverse_intrinsics = np.linalg.inv(k)
    data = []
    for f in range(0, result["F"] - 1, 2):
        track = surface_tracks(video, f, model, rotation[f], translation[f], inverse_intrinsics)
        if track is None:
            continue
        observed = track[1]
        data.append({
            "frame": f, "tracks": len(observed),
            "rgb_motion_px": float(np.median(np.linalg.norm(observed, axis=1))),
            "baseline_flow_error_px": flow_error(track, f, rotation, translation, k),
            "smoothed_flow_error_px": flow_error(track, f, smoothed_r, smoothed_t, k),
        })
    fast = [row for row in data if speed[row["frame"]] >= 8 or depth_speed[row["frame"]] >= 5]
    summary = {}
    for label, rows in {"all_valid": data, "fast": fast}.items():
        summary[label] = {"frame_pairs": len(rows)}
        if rows:
            for key in ("rgb_motion_px", "baseline_flow_error_px", "smoothed_flow_error_px"):
                summary[label][key] = float(np.median([row[key] for row in rows]))
    return {"summary": summary, "samples": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    paths = sorted(BASE.glob("*.json"))
    if len(paths) != 6:
        raise ValueError(f"Expected six result files under {BASE}")
    for path in paths:
        report[path.stem] = check(path)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(path.stem, report[path.stem]["summary"], flush=True)
