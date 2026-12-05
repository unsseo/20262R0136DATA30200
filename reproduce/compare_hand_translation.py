"""Compare joint hand translation and penetration settings on the six graded clips."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def image_metrics(video, result_path, faces):
    result = json.loads(result_path.read_text())
    vertices = np.asarray(result["mano"]["vertices"])
    projected = vertices @ np.asarray(result["intrinsics"]).T
    pixels = np.rint(projected[..., :2] / projected[..., 2:]).astype(np.int32)
    overlaps, shifts = [], []
    for index, points in enumerate(pixels):
        path = ROOT / f"outputs/sam3_hand/{video}/mask_{index:06d}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        observed = (mask > 0).astype(np.uint8)
        obs = cv2.moments(observed, binaryImage=True)
        if obs["m00"] < 100:
            continue
        estimated = np.zeros_like(observed)
        for triangle in points[faces]:
            cv2.fillConvexPoly(estimated, triangle, 1)
        fit = cv2.moments(estimated, binaryImage=True)
        overlaps.append(np.count_nonzero(observed & estimated) / np.count_nonzero(observed | estimated))
        if fit["m00"]:
            delta = [fit[key] / fit["m00"] - obs[key] / obs["m00"] for key in ("m10", "m01")]
            shifts.append(float(np.linalg.norm(delta)))
    return {
        "hand_iou_p05": float(np.quantile(overlaps, 0.05)),
        "centroid_error_p95_px": float(np.quantile(shifts, 0.95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument("--depth-after", type=Path,
                       help="run the depth-only comparison against a completed frozen run directory")
    prior.add_argument("--penetration-after", type=Path,
                       help="increase the penetration weight using a completed depth-only run")
    parser.add_argument("--depth-limit-mm", type=float, default=30.0)
    parser.add_argument("--penetration-multiplier", type=float, default=4.0)
    parser.add_argument("--wait-for-frozen", action="store_true",
                        help="wait up to 30 minutes for the frozen run to finish")
    args = parser.parse_args()
    if args.wait_for_frozen and not args.depth_after:
        parser.error("--wait-for-frozen requires --depth-after")
    if not np.isfinite(args.penetration_multiplier) or args.penetration_multiplier <= 1:
        parser.error("--penetration-multiplier must be greater than 1")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run this in the server terminal that sees the A10G.")
    videos = json.loads((ROOT / "reproduce/videos.json").read_text())
    previous = None
    previous_dir = args.depth_after or args.penetration_after
    if previous_dir:
        if not np.isfinite(args.depth_limit_mm) or args.depth_limit_mm <= 0:
            parser.error("--depth-limit-mm must be positive")
        comparison_path = previous_dir / "comparison.json"
        deadline = time.monotonic() + (1800 if args.wait_for_frozen else 0)
        if args.wait_for_frozen:
            print(f"Waiting for all six comparisons in {comparison_path}", flush=True)
        while True:
            try:
                previous = json.loads(comparison_path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                previous = {}
            if previous.keys() == videos.keys():
                break
            if time.monotonic() >= deadline:
                parser.error("the preceding run must have completed comparisons for all six videos")
            time.sleep(10)
    sys.path.insert(0, str(ROOT / "main"))
    from optimize_hoi import smplx

    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    mode, prefix = "frozen", "freeze_hand_translation_"
    if args.depth_after:
        mode, prefix = "depth_only", "hand_depth_only_"
    if args.penetration_after:
        mode, prefix = "depth_penalty", "hand_depth_penalty_"
    run = Path(tempfile.mkdtemp(prefix=prefix, dir=ROOT / "outputs"))
    print(f"Experiment output: {run}", flush=True)
    comparison = {}
    for video in videos:
        old = json.loads((ROOT / f"outputs/optim/{video}/report.json").read_text())
        track = json.loads((ROOT / f"outputs/fpose/{video}/track_info.json").read_text())
        mesh_frame = Path(track["mesh"]).name.split("_")[1]
        command = [
            sys.executable, "-u", str(ROOT / "main/optimize_hoi.py"), "--video", video,
            "--mesh-frame", mesh_frame, "--freeze-joint-object-depth",
            "--output-dir", str(run),
        ]
        settings = old["config"].copy()
        if previous is None:
            command.append("--freeze-joint-hand-translation")
        else:
            depth_limit = args.depth_limit_mm
            if args.penetration_after:
                preceding = json.loads((previous_dir / f"optim/{video}/report.json").read_text())
                depth_limit = preceding["joint_hand_depth_limit_mm"]
                if depth_limit <= 0 or "depth_only" not in previous[video]:
                    parser.error(f"{video}: expected a completed depth-only experiment")
                settings = preceding["config"].copy()
                settings["pen"] *= args.penetration_multiplier
            command.extend(("--joint-hand-depth-limit-mm", str(depth_limit)))
        for name, value in settings.items():
            command.extend((f"--{name.replace('_', '-')}", str(value)))
        subprocess.run(command, cwd=ROOT, check=True)
        new = json.loads((run / f"optim/{video}/report.json").read_text())
        comparison[video] = dict(previous[video]) if previous is not None else {}
        cases = ((mode, new, run),)
        if previous is None:
            cases = (("baseline", old, ROOT), *cases)
        for name, report, folder in cases:
            metrics = image_metrics(video, folder / f"results/{video}.json", mano.faces)
            stage = report["after_joint"]
            metrics.update({key: stage[key] for key in ("hand_iou", "pen_gt5mm", "contact_k_mean_mm")})
            comparison[video][name] = metrics
        (run / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
        print(video, json.dumps(comparison[video]), flush=True)


if __name__ == "__main__":
    main()
