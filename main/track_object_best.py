"""
SAM3 video object tracking from a text prompt on frame 0, keeping the detection with the
highest score (main/track_object.py keeps the first one, which can be a distractor when the
prompt matches several objects). Mask/overlay format is the same as track_object.py.

Output: outputs/sam3_tracking/<video>/mask_<frame>.png, overlay_<frame>.png, track_meta.json
Run with .venv-sam3:
  .venv-sam3/bin/python main/track_object_best.py --video normal_01 --prompt "small white box"
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_object import CHECKPOINT, ROOT, extract_mask, save_results, to_numpy  # noqa: E402
from sam3.model_builder import build_sam3_video_predictor  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--prompt", required=True)
    a = p.parse_args()

    frame_dir = ROOT / "data" / a.video / "frames"
    frames = sorted(frame_dir.glob("*.jpg"))
    out_dir = ROOT / "outputs" / "sam3_tracking" / a.video
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = Image.open(frames[0]).size

    predictor = build_sam3_video_predictor(checkpoint_path=str(CHECKPOINT), gpus_to_use=[0])
    sid = None
    try:
        sid = predictor.start_session(resource_path=str(frame_dir), offload_video_to_cpu=True,
                                      offload_state_to_cpu=True)["session_id"]
        resp = predictor.add_prompt(session_id=sid, frame_idx=0, text=a.prompt)
        o = resp["outputs"]
        ids = to_numpy(o.get("out_obj_ids", [])).reshape(-1).tolist()
        probs = to_numpy(o.get("out_probs", np.zeros(len(ids)))).reshape(-1).tolist()
        if not ids:
            raise RuntimeError(f"'{a.prompt}' found nothing on frame 0")
        target = ids[int(np.argmax(probs))]
        print(f"detections {list(zip(ids, np.round(probs, 3)))} -> target id {target}", flush=True)
        save_results(frames[0], extract_mask(o, H, W, target), out_dir)

        pixels = {}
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
        "prompt": a.prompt, "detections": list(zip(ids, probs)), "target_id": target,
        "empty_frames": int((px == 0).sum()), "mask_pixels": px.tolist()}))
    print(f"done: empty frames {(px == 0).sum()}/{len(frames)}")


if __name__ == "__main__":
    main()
