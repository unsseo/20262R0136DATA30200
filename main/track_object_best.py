"""Track the SAM3 object selected by foreground points in the first frame."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_object import CHECKPOINT, ROOT, extract_mask, save_results  # noqa: E402
from sam3.model_builder import build_sam3_video_predictor  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--point", nargs=2, type=int, action="append", required=True,
                   metavar=("X", "Y"), help="foreground point in frame 0, in pixels")
    a = p.parse_args()

    frame_dir = ROOT / "data" / a.video / "frames"
    frames = sorted(frame_dir.glob("*.jpg"))
    out_dir = ROOT / "outputs" / "sam3_tracking" / a.video
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(frames[0]) as first_frame:
        W, H = first_frame.size
    if any(not (0 <= x < W and 0 <= y < H) for x, y in a.point):
        p.error("foreground points must be within the first frame")
    points = [[(x + 0.5) / W, (y + 0.5) / H] for x, y in a.point]
    target = 1

    predictor = build_sam3_video_predictor(checkpoint_path=str(CHECKPOINT), gpus_to_use=[0])
    sid = None
    try:
        sid = predictor.start_session(resource_path=str(frame_dir), offload_video_to_cpu=True,
                                      offload_state_to_cpu=True)["session_id"]
        resp = predictor.add_prompt(session_id=sid, frame_idx=0, points=points,
                                    point_labels=[1] * len(points), obj_id=target)
        initial_mask = extract_mask(resp["outputs"], H, W, target)
        if not (initial_mask > 0).any():
            raise RuntimeError(f"{a.video}: point prompts returned no object in frame 0")
        save_results(frames[0], initial_mask, out_dir)

        pixels = {0: int((initial_mask > 0).sum())}
        with torch.inference_mode():
            for r in predictor.propagate_in_video(session_id=sid, propagation_direction="forward",
                                                  start_frame_idx=0, max_frame_num_to_track=len(frames)):
                t = int(r["frame_index"])
                if 0 <= t < len(frames):
                    m = extract_mask(r["outputs"], H, W, target)
                    save_results(frames[t], m, out_dir)
                    pixels[t] = int((m > 0).sum())
                    if t % 50 == 0:
                        print(f"[{t + 1}/{len(frames)}] mask_pixels={pixels[t]}", flush=True)
    finally:
        if sid is not None:
            predictor.close_session(sid)
        predictor.shutdown()

    px = np.array([pixels.get(t, 0) for t in range(len(frames))])
    (out_dir / "track_meta.json").write_text(json.dumps({
        "foreground_points_px": a.point, "target_id": target,
        "empty_frames": int((px == 0).sum()), "mask_pixels": px.tolist()}))
    print(f"done: empty frames {(px == 0).sum()}/{len(frames)}")


if __name__ == "__main__":
    main()
