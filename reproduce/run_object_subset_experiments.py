"""Compare object tracking and geometry changes on three diagnostic clips."""
import argparse
import json
import shutil

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from run_leaderboard_ablations import ROOT, check_results, link, optimize, run

VIDEOS = ("easy_01", "normal_01", "hard_01")
OUTPUT = ROOT / "outputs/object_subset_experiments"


def prepare(case):
    scripts = case / "main"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("data", "mano_models", "submodules"):
        link(case, name, ROOT / name)
    outputs = case / "outputs"
    outputs.mkdir(exist_ok=True)
    for name in ("sam3_tracking", "sam3_hand", "moge", "haptic", "sam3d"):
        link(outputs, name, ROOT / "outputs" / name)
    for name in ("track_pose.py", "optimize_hoi.py"):
        destination = scripts / name
        if not destination.exists():
            shutil.copy2(ROOT / "main" / name, destination)


def summarize(tracking_root, result_root, video):
    track = json.loads((tracking_root / f"outputs/fpose/{video}/track_info.json").read_text())
    report = json.loads((result_root / f"optim/{video}/report.json").read_text())
    result = json.loads((result_root / f"results/{video}.json").read_text())
    six = np.array(result["object"]["rot6d"])
    x = six[:, :3] / np.linalg.norm(six[:, :3], axis=1, keepdims=True)
    y = six[:, 3:] - (six[:, 3:] * x).sum(1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    rotations = np.stack((x, y, np.cross(x, y)), axis=1)
    steps = Rotation.from_matrix(rotations[1:] @ rotations[:-1].transpose(0, 2, 1)).magnitude()
    quality = report["after_joint"]
    return {
        "registration_frame": track["start_frame"],
        "tracking_iou_mean": track["iou_mean"],
        "tracking_iou_p10": track["iou_p10"],
        "object_iou": quality["obj_iou"],
        "hand_iou": quality["hand_iou"],
        "penetration_gt5mm": quality["pen_gt5mm"],
        "max_rotation_step_deg": float(np.rad2deg(steps).max()),
        "object_depth_span_mm": float(np.ptp(np.array(result["object"]["transl"])[:, 2]) * 1000),
        "object_scale_multiplier": report.get("object_scale_multiplier", 1.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="verify and stage inputs without CUDA")
    args = parser.parse_args()
    cases = [OUTPUT / name for name in ("01_early_start", "02_multiframe_registration", "03_multiview_scale_depth")]
    for case in cases:
        prepare(case)
    frames = {}
    for video in VIDEOS:
        info = json.loads((ROOT / f"outputs/fpose/{video}/track_info.json").read_text())
        mesh = ROOT / info["mesh"]
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        frames[video] = int(mesh.name.split("_")[1])
    print(f"Experiment clips and unchanged mesh frames: {frames}", flush=True)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise SystemExit("Run in the server terminal that can see the A10G.")

    comparison = {video: {"current": summarize(ROOT, ROOT / "outputs/hand_depth_penalty_o2bdzcta", video)}
                  for video in VIDEOS}
    for number, case in enumerate(cases):
        tracking = case if number < 2 else cases[1]
        for video, frame in frames.items():
            if number < 2 and not (case / f"outputs/fpose/{video}/track_info.json").is_file():
                run("fpose", case / "main/track_pose.py", "--video", video, "--mesh-frame", frame,
                    "--start", "early", "--initial-score-window", 1 if number == 0 else 5)
            if not (case / f"optim/{video}/report.json").is_file():
                extra = ("--object-depth-weight", "0.25", "--refine-object-scale") if number == 2 else ()
                optimize(video, frame, case, source_root=tracking, freeze_object=True, extra=extra)
            comparison[video][case.name] = summarize(tracking, case, video)
            (OUTPUT / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
        check_results(case, VIDEOS)


if __name__ == "__main__":
    main()
