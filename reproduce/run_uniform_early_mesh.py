"""Generate meshes and initialize poses at the first stable frame of all six videos."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import torch

from run_leaderboard_ablations import ROOT, VIDEOS, link, optimize, package, run
from run_stationary_object_comparison import process

sys.path.insert(0, str(ROOT / "main"))
from track_pose import early_registration_frame, untouched_largest_frame


def source_frames():
    frames = {}
    for video, metadata in VIDEOS.items():
        count = metadata["frames"]
        frame = early_registration_frame(video, count, min_mask=300)
        if frame is None:
            frame = untouched_largest_frame(video, count, min_mask=300)
        if frame is None:
            raise ValueError(f"{video}: no visible, unoccluded object frame")
        for path in (
            ROOT / f"data/{video}/frames/{frame:06d}.jpg",
            ROOT / f"outputs/sam3_tracking/{video}/mask_{frame:06d}.png",
            ROOT / f"outputs/moge/{video}/intrinsics.json",
            ROOT / f"outputs/haptic/{video}/hand.npz",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
        frames[video] = frame
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    case = args.output_dir.resolve()
    frames = source_frames()
    print(f"Mesh and registration frames: {frames}", flush=True)
    if args.check_inputs:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for SAM 3D Objects, FoundationPose and differentiable rasterization.")

    scripts = case / "main"
    scripts.mkdir(parents=True)
    outputs = case / "outputs"
    outputs.mkdir()
    for name in ("data", "mano_models", "submodules"):
        link(case, name, ROOT / name)
    for name in ("sam3_tracking", "sam3_hand", "moge", "haptic"):
        link(outputs, name, ROOT / "outputs" / name)
    for name in ("run_sam3d.py", "refine_mesh.py", "scale_object.py", "track_pose.py", "optimize_hoi.py"):
        shutil.copy2(ROOT / "main" / name, scripts)
    (case / "source_frames.json").write_text(json.dumps(frames, indent=2) + "\n")
    run("sam3d", scripts / "run_sam3d.py", "--items",
        *(f"{video}:{frame}" for video, frame in frames.items()))

    cv2.setNumThreads(2)
    diagnostics = {}
    for video, frame in frames.items():
        for script in ("refine_mesh.py", "scale_object.py"):
            run("sam3d", scripts / script, "--video", video, "--frame", frame)
        run("fpose", scripts / "track_pose.py", "--video", video, "--mesh-frame", frame, "--start", frame)
        optimize(video, frame, case, source_root=case, freeze_object=True)
        diagnostics[video] = process(video, VIDEOS[video]["frames"], case, tracking_root=case, refine=True)
        (case / "stationary_comparison.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    package(case)
    for name in ("render_views.py", "overlay.py", "mesh_view.py"):
        shutil.copy2(ROOT / "tools" / name, case / "tools" / name)
    for video in frames:
        run("fpose", case / "tools/render_views.py", "--video_id", video, "--workers", 2)


if __name__ == "__main__":
    main()
