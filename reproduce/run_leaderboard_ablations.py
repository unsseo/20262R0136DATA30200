"""Build and validate separate six-video packages for the leaderboard ablations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/leaderboard_ablations"
SELECTED = ROOT / "outputs/hand_depth_penalty_o2bdzcta"
FREE_HAND = Path("/home/ubuntu/DATA302_pre_penalty.y5y8kq7b")
VIDEOS = json.loads((ROOT / "reproduce/videos.json").read_text())
FILES = {f"{video}.{extension}" for video in VIDEOS for extension in ("json", "glb")}


def run(stage, script, *args):
    command = [ROOT / f".venv-{stage}/bin/python", "-u", script, *map(str, args)]
    subprocess.run(command, cwd=ROOT, check=True, env={
        **os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
    })


def link(directory, name, source):
    dest = directory / name
    if not dest.is_symlink():
        dest.symlink_to(source, target_is_directory=True)


def copy_results(source, case, videos):
    results = case / "results"
    results.mkdir(parents=True, exist_ok=True)
    for video in videos:
        for extension in ("json", "glb"):
            filename = f"{video}.{extension}"
            shutil.copy2(source / "results" / filename, results / filename)


def check_results(case, videos):
    tools = case / "tools"
    tools.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "tools/check_results.py", tools)
    for name in ("data", "mano_models"):
        link(case, name, ROOT / name)
    for video in videos:
        metadata = VIDEOS[video]
        result = json.loads((case / f"results/{video}.json").read_text())
        if (result["video_id"], result["format_version"], result["num_frames"], result["object"]["mesh"]) != (
            video, "1.0", metadata["frames"], f"{video}.glb"
        ):
            raise ValueError(f"{case.name}: invalid result metadata for {video}")
        run("fpose", tools / "check_results.py", "--video", video)
        checked = json.loads((case / f"outputs/export/{video}_check.json").read_text())["checks"]
        if len(checked) != 17 or not all(checked.values()):
            raise ValueError(f"{case.name}: format check failed for {video}")


def package(case):
    check_results(case, VIDEOS)
    pending = case / "results.pending.zip"
    with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(FILES):
            archive.write(case / "results" / name, name)
    with ZipFile(pending) as archive:
        if set(archive.namelist()) != FILES or archive.testzip() is not None:
            raise ValueError(f"{case.name}: damaged result archive")
    pending.replace(case / "results.zip")
    print(f"Verified {case / 'results.zip'}", flush=True)


def optimize(video, frame, case, *, source_root=ROOT, freeze_object, extra=()):
    report = json.loads((SELECTED / f"optim/{video}/report.json").read_text())
    args = ["--video", video, "--mesh-frame", frame, "--output-dir", case,
            "--joint-hand-depth-limit-mm", report["joint_hand_depth_limit_mm"]]
    if freeze_object:
        args.append("--freeze-joint-object-depth")
    for key, value in report["config"].items():
        args.extend((f"--{key.replace('_', '-')}", value))
    args.extend(extra)
    print(f"{case.name}: optimizing {video}, SAM 3D frame {frame}", flush=True)
    run("fpose", source_root / "main/optimize_hoi.py", *args)


def early_start_experiment():
    case = OUTPUT / "04_early_registration"
    if (case / "results.zip").is_file():
        print(f"Already verified {case / 'results.zip'}", flush=True)
        return
    scripts = case / "main"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("data", "mano_models", "submodules"):
        link(case, name, ROOT / name)
    outputs = case / "outputs"
    outputs.mkdir(exist_ok=True)
    for name in ("sam3_tracking", "sam3_hand", "moge", "haptic", "sam3d"):
        link(outputs, name, ROOT / "outputs" / name)
    for name in ("track_pose.py", "optimize_hoi.py"):
        shutil.copy2(ROOT / "main" / name, scripts)

    diagnostics = {}
    for video in ("hard_02", *(v for v in VIDEOS if v != "hard_02")):
        original = ROOT / f"outputs/fpose/{video}"
        updated = outputs / "fpose" / video
        info = json.loads((original / "track_info.json").read_text())
        frame = int(Path(info["mesh"]).name.split("_")[1])
        if not (updated / "track_info.json").is_file():
            run("fpose", scripts / "track_pose.py", "--video", video, "--mesh-frame", frame, "--start", "early")
        diagnostics[video] = {}
        for name, folder in (("baseline", original), ("early", updated)):
            track = json.loads((folder / "track_info.json").read_text())
            poses = np.load(folder / "poses.npy")
            early = poses[:16]
            angle = Rotation.from_matrix(early[:, :3, :3] @ early[0, :3, :3].T).magnitude()
            diagnostics[video][name] = {
                "start_frame": track["start_frame"],
                "iou_mean": track["iou_mean"],
                "iou_p10": track["iou_p10"],
                "first_16_frames_max_rotation_deg": float(np.rad2deg(angle).max()),
                "first_16_frames_max_depth_shift_mm": float(np.abs(early[:, 2, 3] - early[0, 2, 3]).max() * 1000),
            }
        (case / "tracking_comparison.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
        print(video, json.dumps(diagnostics[video]), flush=True)
        if not (case / f"optim/{video}/report.json").is_file():
            optimize(video, frame, case, source_root=case, freeze_object=True)
    package(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true", help="package the existing free-hand result on CPU")
    parser.add_argument("--early-start-only", action="store_true",
                        help="retrack all six videos with the same early registration rule")
    args = parser.parse_args()
    if args.early_start_only:
        if not torch.cuda.is_available():
            raise SystemExit("GPU experiments need the server terminal that can see the A10G.")
        early_start_experiment()
        return
    baseline = OUTPUT / "01_point_free_hand"
    if not (baseline / "results.zip").is_file():
        copy_results(FREE_HAND, baseline, VIDEOS)
        package(baseline)
    if args.baseline_only:
        return
    if not torch.cuda.is_available():
        raise SystemExit("GPU experiments need the server terminal that can see the A10G.")

    depth = OUTPUT / "02_object_depth_unfrozen"
    if not (depth / "results.zip").is_file():
        for video in VIDEOS:
            if (depth / f"optim/{video}/report.json").is_file():
                continue
            info = json.loads((ROOT / f"outputs/fpose/{video}/track_info.json").read_text())
            frame = int(Path(info["mesh"]).name.split("_")[1])
            optimize(video, frame, depth, freeze_object=False)
        package(depth)

    representative = OUTPUT / "03_hard_01_frame_596"
    if not (representative / "results.zip").is_file():
        video, frame = "hard_01", 596
        copy_results(SELECTED, representative, (v for v in VIDEOS if v != video))
        for name in ("data", "mano_models", "submodules"):
            link(representative, name, ROOT / name)
        outputs = representative / "outputs"
        outputs.mkdir(exist_ok=True)
        for name in ("sam3_tracking", "sam3_hand", "moge", "haptic"):
            link(outputs, name, ROOT / "outputs" / name)
        scripts = representative / "main"
        scripts.mkdir(exist_ok=True)
        for name in ("run_sam3d.py", "refine_mesh.py", "scale_object.py", "track_pose.py", "optimize_hoi.py"):
            shutil.copy2(ROOT / "main" / name, scripts)
        if not (representative / f"optim/{video}/report.json").is_file():
            for script in ("run_sam3d.py", "refine_mesh.py", "scale_object.py"):
                run("sam3d", scripts / script, "--video", video, "--frame", frame)
            run("fpose", scripts / "track_pose.py", "--video", video, "--mesh-frame", frame)
            optimize(video, frame, representative, source_root=representative, freeze_object=True)
        package(representative)


if __name__ == "__main__":
    main()
