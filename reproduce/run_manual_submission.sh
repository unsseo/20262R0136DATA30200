#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "${1:-}" != "--artifacts-only" ]]; then
.venv-sam3/bin/python - <<'PY'
import json
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this terminal. Run from the server terminal that sees the A10G.")
videos = json.loads(Path("reproduce/videos.json").read_text())
for video, info in videos.items():
    frames = Path("data") / video / "frames"
    expected = {f"{i:06d}.jpg" for i in range(info["frames"])}
    if {p.name for p in frames.glob("*.jpg")} != expected:
        raise SystemExit(f"{video}: missing or extra input frames in {frames}")
print(torch.cuda.get_device_name(0), flush=True)
PY

.venv-sam3d/bin/python -u main/run.py --config main/config.yaml
fi

for video in easy_01 easy_02 normal_01 normal_02 hard_01 hard_02; do
    .venv-fpose/bin/python tools/check_results.py --video "$video"
    python3 - "$video" <<'PY'
import json
import sys
from pathlib import Path

video = sys.argv[1]
checks = json.loads(Path(f"outputs/export/{video}_check.json").read_text())["checks"]
if len(checks) != 17 or not all(checks.values()):
    raise SystemExit(f"{video}: one or more result checks failed")
PY
    .venv-fpose/bin/python tools/render_views.py --video_id "$video" --workers 2
done

python3 - <<'PY'
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

videos = json.loads(Path("reproduce/videos.json").read_text())
for video, meta in videos.items():
    frame_count = meta["frames"]
    result = json.loads(Path(f"results/{video}.json").read_text())
    if (result["video_id"], result["format_version"], result["num_frames"], result["object"]["mesh"]) != (
        video, "1.0", frame_count, f"{video}.glb"
    ):
        raise SystemExit(f"{video}: result metadata mismatch")
    for view in ("front", "side"):
        path = f"outputs/render/{video}_{view}.mp4"
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", path,
        ])
        stream, = json.loads(probe)["streams"]
        if (stream["avg_frame_rate"], int(stream["nb_frames"])) != ("30/1", frame_count):
            raise SystemExit(f"{path}: render frame count or frame rate mismatch")
    track = json.loads(Path(f"outputs/sam3_tracking/{video}/track_meta.json").read_text())
    print(f"{video}: SAM3 empty masks {track['empty_frames']}/{frame_count}, format and renders verified")

pending = Path("outputs/results.pending.zip")
with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
    for video in videos:
        for extension in ("json", "glb"):
            name = f"{video}.{extension}"
            archive.write(Path("results") / name, arcname=name)
with ZipFile(pending) as archive:
    if len(archive.namelist()) != 12 or archive.testzip() is not None:
        raise SystemExit("Result ZIP failed integrity verification")
pending.replace("results.zip")
PY
