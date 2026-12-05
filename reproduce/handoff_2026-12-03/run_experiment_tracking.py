"""Run point tracking for the six graded videos with the SAM3 virtualenv."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, help="JSON exported after manually selecting points")
    parser.add_argument("--validate-only", action="store_true", help="validate coordinates without CUDA")
    args = parser.parse_args()

    videos = json.loads((root / "reproduce/videos.json").read_text())
    experiment_points = root / "outputs/experiment_object_points.json"
    point_file = args.points or experiment_points
    points = json.loads(point_file.read_text())
    if not isinstance(points, dict) or points.keys() != videos.keys():
        parser.error("The points must cover exactly the six graded videos.")
    for video, coordinates in points.items():
        with Image.open(root / "data" / video / "frames/000000.jpg") as frame:
            width, height = frame.size
        if not isinstance(coordinates, list) or not 1 <= len(coordinates) <= 3:
            parser.error(f"{video}: expected 1–3 foreground points.")
        for point in coordinates:
            if (not isinstance(point, list) or len(point) != 2
                    or any(type(value) is not int for value in point)
                    or not (0 <= point[0] < width and 0 <= point[1] < height)):
                parser.error(f"{video}: invalid pixel coordinate {point!r}.")

    if args.validate_only:
        print(f"Validated first-frame coordinates for {len(points)} videos.")
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this terminal. Check nvidia-smi first.")

    prefix = "point_manual_" if args.points else "point_experiment_"
    run = Path(tempfile.mkdtemp(prefix=prefix, dir=root / "outputs"))
    print(f"GPU: {torch.cuda.get_device_name(0)}. Run directory: {run}", flush=True)
    for name in ("data", "submodules"):
        (run / name).symlink_to(root / name, target_is_directory=True)
    scripts = run / "main"
    scripts.mkdir()
    tracker = scripts / "track_object_best.py"
    shutil.copyfile(here / "point_pipeline" / tracker.name, tracker)
    shutil.copyfile(root / "main/track_object.py", scripts / "track_object.py")
    shutil.copyfile(point_file, run / "points.json")

    for video, meta in videos.items():
        args = [sys.executable, "-u", str(tracker), "--video", video]
        for x, y in points[video]:
            args.extend(("--point", str(x), str(y)))
        print(f"Tracking {video}", flush=True)
        subprocess.run(args, cwd=run, check=True)
        output = run / "outputs/sam3_tracking" / video
        track = json.loads((output / "track_meta.json").read_text())
        expected = meta["frames"]
        masks = {path.name for path in output.glob("mask_*.png")}
        if masks != {f"mask_{i:06d}.png" for i in range(expected)}:
            raise RuntimeError(f"{video}: missing or extra masks in {output}")
        print(f"{video}: {expected} masks, {track['empty_frames']} empty", flush=True)


if __name__ == "__main__":
    main()
