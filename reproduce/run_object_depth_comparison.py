"""Compare fixed-scale object depth fitting against the scored six-video baseline."""

import argparse
import json
from pathlib import Path

import torch

from run_leaderboard_ablations import ROOT, SELECTED, VIDEOS, optimize, package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for the candidate results")
    parser.add_argument("--check-inputs", action="store_true",
                        help="resolve the baseline inputs without running CUDA")
    args = parser.parse_args()
    case = args.output_dir.resolve()
    frames = {}
    for video, meta in VIDEOS.items():
        tracking = ROOT / "outputs/fpose" / video
        info = json.loads((tracking / "track_info.json").read_text())
        mesh = ROOT / info["mesh"]
        baseline = json.loads((SELECTED / "optim" / video / "report.json").read_text())
        if not baseline["freeze_joint_object_depth"]:
            raise ValueError(f"{video}: expected the baseline to freeze joint object depth")
        for path in (mesh, tracking / "poses.npy",
                     ROOT / f"outputs/haptic/{video}/hand.npz",
                     ROOT / f"outputs/moge/{video}/intrinsics.json"):
            if not path.is_file():
                raise FileNotFoundError(path)
        depth = ROOT / f"outputs/moge/{video}/depth"
        if any(not (depth / f"{i:06d}.png").is_file() for i in range(meta["frames"])):
            raise ValueError(f"{video}: missing MoGe depth frames")
        frames[video] = int(mesh.name.split("_")[1])
    print(f"Baseline mesh frames: {frames}", flush=True)
    if args.check_inputs:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for differentiable rasterization.")
    case.mkdir(parents=True)
    for video, frame in frames.items():
        optimize(video, frame, case, freeze_object=True, extra=("--object-depth-weight", "0.25"))
    package(case)


if __name__ == "__main__":
    main()
