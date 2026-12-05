"""Run the RGB re-registration comparison on hard_02 only."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from run_leaderboard_ablations import ROOT, VIDEOS, check_results, link, optimize, run
from run_stationary_object_comparison import process

VIDEO = "hard_02"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rgb-penalty-weight", type=float, default=0.0,
                        help="positive weight uses a ranking penalty instead of the RGB gate")
    args = parser.parse_args()
    case = args.output_dir.resolve()
    baseline = json.loads((ROOT / f"outputs/fpose/{VIDEO}/track_info.json").read_text())
    mesh_frame = int(Path(baseline["mesh"]).name.split("_")[1])
    if not (ROOT / baseline["mesh"]).is_file():
        raise FileNotFoundError(baseline["mesh"])
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for FoundationPose and differentiable rasterization.")

    scripts = case / "main"
    scripts.mkdir(parents=True)
    outputs = case / "outputs"
    outputs.mkdir()
    for name in ("data", "mano_models", "submodules"):
        link(case, name, ROOT / name)
    for name in ("sam3_tracking", "sam3_hand", "sam3d", "moge", "haptic"):
        link(outputs, name, ROOT / "outputs" / name)
    for name in ("track_pose.py", "optimize_hoi.py"):
        shutil.copy2(ROOT / "main" / name, scripts)
    run("fpose", scripts / "track_pose.py", "--video", VIDEO, "--mesh-frame", mesh_frame,
        "--start", baseline["start_frame"], "--rgb-recovery",
        "--rgb-penalty-weight", args.rgb_penalty_weight)
    optimize(VIDEO, mesh_frame, case, source_root=case, freeze_object=True)
    summary = process(VIDEO, VIDEOS[VIDEO]["frames"], case, tracking_root=case)
    (case / "stationary_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    check_results(case, (VIDEO,))
    print(f"Verified {case / 'results' / (VIDEO + '.json')}", flush=True)


if __name__ == "__main__":
    main()
