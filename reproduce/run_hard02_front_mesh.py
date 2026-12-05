"""Reconstruct and evaluate hard_02 from a trigger-visible SAM 3D frame."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

from run_leaderboard_ablations import ROOT, VIDEOS, check_results, link, optimize, run
from run_stationary_object_comparison import process

VIDEO = "hard_02"
SOURCE = 0


def mesh_color_diagnostic(path):
    mesh = trimesh.load(path, force="mesh")
    colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(float)
    red = (colors[:, 0] > 1.35 * colors[:, 1]) & (colors[:, 0] > 1.15 * colors[:, 2])
    return {"vertices": len(colors), "strong_red_vertices": int((red & (colors[:, 0] > 55)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    case = args.output_dir.resolve()

    frame = ROOT / f"data/{VIDEO}/frames/{SOURCE:06d}.jpg"
    mask_path = ROOT / f"outputs/sam3_tracking/{VIDEO}/mask_{SOURCE:06d}.png"
    old_mesh = ROOT / f"outputs/sam3d/{VIDEO}/mesh_000476_refined_metric.glb"
    for path in (frame, mask_path, old_mesh, ROOT / f"outputs/haptic/{VIDEO}/hand.npz",
                 ROOT / "submodules/sam-3d-objects/checkpoints/hf/pipeline.yaml"):
        if not path.is_file():
            raise FileNotFoundError(path)
    mask = cv2.imread(str(mask_path), 0) > 0
    hsv = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    trigger_pixels = int((mask & ((h < 12) | (h > 155)) & (s > 110) & (v > 55)).sum())
    print(f"Frame {SOURCE}: {mask.sum()} mask pixels, {trigger_pixels} saturated red pixels", flush=True)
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
    common_args = ("--video", VIDEO, "--frame", SOURCE)
    run("sam3d", scripts / "run_sam3d.py", *common_args)
    run("sam3d", scripts / "refine_mesh.py", *common_args)
    run("sam3d", scripts / "scale_object.py", *common_args)
    mesh_dir = outputs / "sam3d" / VIDEO
    diagnostics = {
        "source_frame": SOURCE,
        "source_red_pixels": trigger_pixels,
        "previous_mesh_color": mesh_color_diagnostic(old_mesh),
        "new_raw_mesh_color": mesh_color_diagnostic(mesh_dir / f"mesh_{SOURCE:06d}_raw.glb"),
        "new_metric_mesh_color": mesh_color_diagnostic(mesh_dir / f"mesh_{SOURCE:06d}_refined_metric.glb"),
    }
    (case / "mesh_comparison.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    run("fpose", scripts / "track_pose.py", "--video", VIDEO, "--mesh-frame", SOURCE, "--start", SOURCE)
    optimize(VIDEO, SOURCE, case, source_root=case, freeze_object=True)
    cv2.setNumThreads(2)
    summary = process(VIDEO, VIDEOS[VIDEO]["frames"], case, tracking_root=case, refine=True)
    (case / "stationary_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    check_results(case, (VIDEO,))
    for name in ("render_views.py", "overlay.py", "mesh_view.py"):
        shutil.copy2(ROOT / "tools" / name, case / "tools" / name)
    run("fpose", case / "tools/render_views.py", "--video_id", VIDEO, "--workers", 2)


if __name__ == "__main__":
    main()
