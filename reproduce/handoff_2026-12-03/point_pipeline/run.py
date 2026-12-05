"""
Entry point: runs the whole HOI pipeline for every video in main/config.yaml and writes
results/<video>.json + results/<video>.glb (README §5).

  .venv-sam3d/bin/python main/run.py              # all videos, skip stages whose outputs exist
  .venv-sam3d/bin/python main/run.py --videos easy_01   # a subset
  .venv-sam3d/bin/python main/run.py --force      # recompute every stage

Stages (environment):
  1 frames       data/<v>.mp4 -> data/<v>/frames            (system ffmpeg)
  2 object mask  SAM3 video tracking, point prompts            (sam3)   track_object_best.py
  3 hand mask    SAM3 "hand", per frame or video tracking    (sam3)   segment_hand.py / track_hand.py
  4 mesh         SAM 3D Objects on one frame (+patches)      (sam3d)  run_sam3d.py
  5 refine       outer shell, <=8k faces, centered           (sam3d)  refine_mesh.py
  6 depth + K    MoGe-2, fixed camera                        (moge)   estimate_depth.py
  7 scale        metric scale by area matching               (sam3d)  scale_object.py
  8 hand         HaPTIC with the MoGe-2 K                    (haptic) run_haptic.py
  9 object pose  FoundationPose register + track             (fpose)  track_pose.py
 10 optimize     3-stage post-optimization, JSON + GLB       (fpose)  optimize_hoi.py
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "main"


def sh(env, script, *args):
    cmd = [str(ROOT / env), str(MAIN / script), *map(str, args)]
    print("  $", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def extract_frames(video):
    out = ROOT / "data" / video / "frames"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(ROOT / "data" / f"{video}.mp4"),
                    "-vsync", "0", "-start_number", "0", "-q:v", "2", str(out / "%06d.jpg")], check=True)


def select_sam3d_frame(video, margin=3):
    """Largest object mask among frames where the hand mask does not touch it."""
    from scipy import ndimage
    best, best_px = None, -1
    for om_path in sorted((ROOT / "outputs" / "sam3_tracking" / video).glob("mask_*.png")):
        t = om_path.stem.split("_")[1]
        om = np.array(Image.open(om_path)) > 0
        hp = ROOT / "outputs" / "sam3_hand" / video / f"mask_{t}.png"
        hm = np.array(Image.open(hp)) > 0 if hp.exists() else np.zeros_like(om)
        if (ndimage.binary_dilation(hm, iterations=margin) & om).any():
            continue
        if om.sum() > best_px:
            best, best_px = int(t), int(om.sum())
    if best is None:
        raise RuntimeError(f"{video}: no frame with an untouched object; set sam3d_frame in config")
    return best


def run_all(videos, cfg, force):
    """Stage-major order: each model is loaded once per stage (SAM 3D handles all videos in
    one process) and every stage finishes for all videos before the next one starts."""
    out, envs, V = ROOT / "outputs", cfg["envs"], cfg["videos"]
    done = lambda p: (not force) and Path(p).exists()  # noqa: E731
    hand_mode = cfg.get("hand_mask", "per_frame")

    print("== stage 1-3: frames, SAM3 object and hand masks", flush=True)
    for v in videos:
        if not (ROOT / "data" / v / "frames" / "000000.jpg").exists():
            extract_frames(v)
        if not done(out / "sam3_tracking" / v / "mask_000000.png"):
            prompts = [arg for x, y in V[v]["object_points"] for arg in ("--point", x, y)]
            sh(envs["sam3"], "track_object_best.py", "--video", v, *prompts)
        if not done(out / "sam3_hand" / v / "boxes.json"):
            if hand_mode == "tracking":
                sh(envs["sam3"], "track_hand.py", "--video", v, "--out", "sam3_hand")
            else:
                sh(envs["sam3"], "segment_hand.py", "--video", v)

    frames = {v: V[v].get("sam3d_frame") if V[v].get("sam3d_frame") is not None else select_sam3d_frame(v)
              for v in videos}
    print("== stage 4: SAM 3D frames", frames, flush=True)
    todo = [f"{v}:{f}" for v, f in frames.items() if not done(out / "sam3d" / v / f"mesh_{f:06d}_raw.glb")]
    if todo:
        sh(envs["sam3d"], "run_sam3d.py", "--items", *todo)

    print("== stage 5-7: mesh refinement, MoGe-2, metric scale", flush=True)
    for v, f in frames.items():
        if not done(out / "sam3d" / v / f"mesh_{f:06d}_refined_norm.glb"):
            sh(envs["sam3d"], "refine_mesh.py", "--video", v, "--frame", f)
        if not done(out / "moge" / v / "intrinsics.json"):
            sh(envs["moge"], "estimate_depth.py", "--video", v)
        if not done(out / "sam3d" / v / f"mesh_{f:06d}_refined_metric.glb"):
            sh(envs["sam3d"], "scale_object.py", "--video", v, "--frame", f)

    print("== stage 8-10: HaPTIC, FoundationPose, post-optimization", flush=True)
    joint_depth_args = ["--freeze-joint-object-depth"] if cfg.get("freeze_joint_object_depth") else []
    for v, f in frames.items():
        hand_info = out / "haptic" / v / "hand_info.json"
        if force or not hand_info.exists() or "moge" not in json.loads(hand_info.read_text())["intrinsics_source"]:
            sh(envs["haptic"], "run_haptic.py", "--video", v, "--intrinsics", out / "moge" / v / "intrinsics.json")
        if not done(out / "fpose" / v / "poses.npy"):
            sh(envs["fpose"], "track_pose.py", "--video", v, "--mesh-frame", f)
        sh(envs["fpose"], "optimize_hoi.py", "--video", v, "--mesh-frame", f, *joint_depth_args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(MAIN / "config.yaml"))
    p.add_argument("--videos", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    videos = a.videos or list(cfg["videos"])
    run_all(videos, cfg, a.force)
    print("done:", ", ".join(videos))


if __name__ == "__main__":
    sys.exit(main())
