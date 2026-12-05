"""Build a six-video candidate using RGB flow and held-out geometry checks."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from run_object_motion_ablation import BASE, render_comparison, smooth_pose
from check_object_motion_flow import flow_error, surface_tracks
from run_leaderboard_ablations import package
from run_object_score_audit import contact, frame_inputs, measure, scene
from overlay import load_result
from render_views import hand_faces

WINDOW = 24


def tapered_pose(baseline, offsets, frames, mode, strength):
    rotation, translation = (part.copy() for part in baseline)
    rotation_offset, translation_offset = offsets
    # Leave both boundaries at the original pose.
    taper = np.minimum(1., np.minimum(frames - frames[0], frames[-1] - frames) / 4)
    weight = taper[:, None] * strength
    if mode in ("rotation", "both"):
        delta = Rotation.from_rotvec(weight * rotation_offset[frames]).as_matrix()
        rotation[frames] = delta @ rotation[frames]
    if mode in ("translation", "both"):
        translation[frames] += weight * translation_offset[frames]
    return rotation, translation


def evaluate_geometry(video, result, model, baseline, candidate, frames, depth_center):
    iou_change, depth, interaction_change = [], [], []
    kernel = np.ones((11, 11), np.uint8)
    for f in frames:
        observation = frame_inputs(video, f)
        pose0 = [component[f] for component in baseline]
        pose1 = [component[f] for component in candidate]
        i0, p0, o0 = measure(model, *pose0, result["K"], observation)
        i1, p1, o1 = measure(model, *pose1, result["K"], observation)
        iou_change.append(i1 - i0)
        if np.isfinite([p0, o0, p1, o1]).all():
            depth.append((abs(p0 - o0 - depth_center), abs(p1 - o1 - depth_center)))
        if (observation[0] & (cv2.dilate(observation[1].astype("uint8"), kernel) > 0)).any():
            interaction_change.append(np.subtract(contact(model, result, f, *pose1),
                                                  contact(model, result, f, *pose0)))
    depth_p90 = np.percentile(depth, 90, axis=0).tolist() if depth else None
    contact_p90 = np.percentile(interaction_change, 90, axis=0).tolist() if interaction_change else None
    return {
        "mean_iou_change": float(np.mean(iou_change)),
        "min_iou_change": float(np.min(iou_change)),
        "valid_depth_frames": len(depth),
        "depth_p90_mm": depth_p90,
        "near_hand_frames": len(interaction_change),
        "contact_gap_and_penetration_change_p90_mm": contact_p90,
    }


def choose(video, result):
    model = scene(result)
    k = result["K"]
    inverse_k = np.linalg.inv(k)
    rotation, translation = baseline = (result["R"], result["t"])
    smooth_r, smooth_t = smooth_pose(*baseline, 2)
    rotation_offset = Rotation.from_matrix(smooth_r @ rotation.transpose(0, 2, 1)).as_rotvec()
    translation_offset = smooth_t - translation
    final_r, final_t = rotation.copy(), translation.copy()
    center_rows = [measure(model, rotation[f], translation[f], k, frame_inputs(video, f))
                   for f in range(0, result["F"], 12)]
    depth_center = float(np.nanmean([p - o for _, p, o in center_rows]))
    windows = []
    for start in range(0, result["F"], WINDOW):
        end = min(start + WINDOW, result["F"])
        if end - start < 16:
            continue
        frames = np.arange(start, end)
        fit, held = {}, {}
        for f in range(start, end - 1, 2):
            track = surface_tracks(video, f, model, rotation[f], translation[f], inverse_k)
            if track is not None:
                (fit if f % 4 == 0 else held)[f] = track
        if len(fit) < 4 or len(held) < 4:
            continue

        def error(poses, tracks):
            return float(np.median([flow_error(track, f, *poses, k) for f, track in tracks.items()]))

        fit_before = error(baseline, fit)
        if fit_before < .65:
            continue
        candidates = []
        for mode in ("rotation", "translation", "both"):
            for strength in (.5, 1.):
                r, t = tapered_pose(baseline, (rotation_offset, translation_offset),
                                    frames, mode, strength)
                candidates.append((error((r, t), fit), mode, strength, r, t))
        fit_after, mode, strength, r, t = min(candidates, key=lambda item: item[0])
        row = {"window": [start, end - 1], "mode": mode, "strength": strength,
               "fit_flow_px": [fit_before, fit_after], "accepted": False}
        windows.append(row)
        if fit_before - fit_after < .10:
            row["decision"] = "insufficient fit improvement"
            continue
        held_before, held_after = error(baseline, held), error((r, t), held)
        row["held_flow_px"] = [held_before, held_after]
        # Geometry uses odd frames across the window, interleaved with RGB pair starts.
        geometry_frames = np.arange(start + 1, end, 2)
        geometry = evaluate_geometry(video, result, model, baseline, (r, t),
                                     geometry_frames, depth_center)
        row["geometry"] = geometry
        checks = {
            "held_flow": held_before - held_after >= .06,
            "silhouette": geometry["mean_iou_change"] >= -.005 and geometry["min_iou_change"] >= -.035,
            "depth": geometry["valid_depth_frames"] >= 6 and
                     geometry["depth_p90_mm"][1] <= geometry["depth_p90_mm"][0] + .5,
            "interaction": all(value <= .5 for value in
                               (geometry["contact_gap_and_penetration_change_p90_mm"] or [])),
        }
        row["checks"] = checks
        row["accepted"] = all(checks.values())
        if row["accepted"]:
            final_r[frames], final_t[frames] = r[frames], t[frames]
    return (final_r, final_t), windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "results").mkdir()
    cv2.setNumThreads(1)
    paths = sorted(BASE.glob("*.json"))
    if len(paths) != 6:
        raise ValueError(f"Expected six result files under {BASE}")
    report = {}
    accepted_clips = []
    for path in paths:
        result = load_result(path)
        (rotation, translation), windows = choose(path.stem, result)
        accepted = [row for row in windows if row["accepted"]]
        report[path.stem] = {"accepted_windows": len(accepted), "windows": windows}
        target = output / "results" / path.name
        mesh = path.with_suffix(".glb")
        copyfile(mesh, target.with_suffix(".glb"))
        if accepted:
            bundle = json.loads(path.read_text())
            modified = ((rotation != result["R"]).any(axis=(1, 2))
                        | (translation != result["t"]).any(axis=1))
            for f in np.flatnonzero(modified):
                bundle["object"]["rot6d"][f] = rotation[f, :2].reshape(6).round(8).tolist()
                bundle["object"]["transl"][f] = translation[f].round(8).tolist()
            target.write_text(json.dumps(bundle, separators=(",", ":")) + "\n")
            largest = max(accepted, key=lambda row: row["held_flow_px"][0] - row["held_flow_px"][1])
            accepted_clips.append((path.stem, result, (rotation, translation), largest["window"]))
        else:
            copyfile(path, target)
        (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(path.stem, "accepted", [row["window"] for row in accepted], flush=True)
    if accepted_clips:
        package(output)
        triangles = hand_faces()
        for video, result, pose, window in accepted_clips:
            render_comparison(output / f"{video}_accepted_side_views.mp4", video, result,
                              {"55.9 baseline": (result["R"], result["t"]), "guarded": pose},
                              sum(window) // 2, triangles)


if __name__ == "__main__":
    main()
