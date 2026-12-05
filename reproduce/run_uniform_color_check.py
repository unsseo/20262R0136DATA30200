"""Re-track all six videos from the early-mesh SAM 3D meshes with the mesh-color pose check.

Same meshes, start frames, optimization and stationary correction as run_uniform_early_mesh.py;
the only change is track_pose.py --color-check-every N (one value for every video)."""

import argparse
import json
import shutil
from pathlib import Path

import cv2

from run_leaderboard_ablations import ROOT, VIDEOS, link, optimize, package, run
from run_stationary_object_comparison import process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mesh-case", type=Path, default=ROOT / "outputs/uniform_early_mesh")
    parser.add_argument("--color-check-every", type=int, default=10)
    parser.add_argument("--color-gain", type=float, default=0.25)
    parser.add_argument("--videos", nargs="*", default=list(VIDEOS))
    parser.add_argument("--track-only", action="store_true")
    args = parser.parse_args()
    case = args.output_dir.resolve()
    mesh_case = args.mesh_case.resolve()
    frames = json.loads((mesh_case / "source_frames.json").read_text())

    scripts = case / "main"
    scripts.mkdir(parents=True, exist_ok=True)
    outputs = case / "outputs"
    outputs.mkdir(exist_ok=True)
    for name in ("data", "mano_models", "submodules"):
        link(case, name, ROOT / name)
    for name in ("sam3_tracking", "sam3_hand", "moge", "haptic"):
        link(outputs, name, ROOT / "outputs" / name)
    link(outputs, "sam3d", mesh_case / "outputs/sam3d")  # reuse the meshes, read only
    for name in ("track_pose.py", "optimize_hoi.py"):
        shutil.copy2(ROOT / "main" / name, scripts)
    (case / "source_frames.json").write_text(json.dumps(frames, indent=2) + "\n")

    cv2.setNumThreads(2)
    for video in args.videos:
        frame = frames[video]
        if not (outputs / "fpose" / video / "track_info.json").is_file():
            run("fpose", scripts / "track_pose.py", "--video", video, "--mesh-frame", frame, "--start", frame,
                "--color-check-every", args.color_check_every, "--color-gain", args.color_gain)
        if args.track_only:
            continue
        optimize(video, frame, case, source_root=case, freeze_object=True)
        diagnostics = process(video, VIDEOS[video]["frames"], case, tracking_root=case, refine=True)
        (case / f"stationary_comparison_{video}.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    if not args.track_only and all((case / "results" / f"{v}.json").is_file() for v in VIDEOS):
        package(case)


if __name__ == "__main__":
    main()
