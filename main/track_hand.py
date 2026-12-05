"""
Hand masks by SAM3 video tracking (alternative to the per-frame main/segment_hand.py).

Text prompt "hand" on frame 0; among the detections, the hand closest to the object mask
on frame 0 is the target (the interacting hand), then it is propagated through the video.
Output format is the same as segment_hand.py.

Output: outputs/sam3_hand_track/<video>/mask_<frame>.png, boxes.json
Run with .venv-sam3:
  .venv-sam3/bin/python main/track_hand.py --video easy_02
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segment_hand import box_distance  # noqa: E402
from track_object import CHECKPOINT, ROOT, extract_mask, to_numpy  # noqa: E402
from sam3.model_builder import build_sam3_video_predictor  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--prompt", default="hand")
    p.add_argument("--object-masks", default="sam3_tracking")
    p.add_argument("--out", default="sam3_hand_track")
    a = p.parse_args()

    frame_dir = ROOT / "data" / a.video / "frames"
    frames = sorted(frame_dir.glob("*.jpg"))
    W, H = Image.open(frames[0]).size
    out_dir = ROOT / "outputs" / a.out / a.video
    out_dir.mkdir(parents=True, exist_ok=True)
    obj0 = np.array(Image.open(ROOT / "outputs" / a.object_masks / a.video / "mask_000000.png")) > 0

    predictor = build_sam3_video_predictor(checkpoint_path=str(CHECKPOINT), gpus_to_use=[0])
    sid = None
    masks = {}
    try:
        sid = predictor.start_session(resource_path=str(frame_dir), offload_video_to_cpu=True,
                                      offload_state_to_cpu=True)["session_id"]
        o = predictor.add_prompt(session_id=sid, frame_idx=0, text=a.prompt)["outputs"]
        ids = to_numpy(o.get("out_obj_ids", [])).reshape(-1).tolist()
        if not ids:
            raise RuntimeError("no hand on frame 0")
        dists = []
        for oid in ids:
            m = extract_mask(o, H, W, oid) > 0
            ys, xs = np.nonzero(m)
            dists.append(box_distance([xs.min(), ys.min(), xs.max(), ys.max()], obj0) if len(xs) else 1e9)
        target = ids[int(np.argmin(dists))] if obj0.any() else ids[0]
        print(f"hands on frame 0: {list(zip(ids, np.round(dists, 1)))} -> target {target}", flush=True)
        masks[0] = extract_mask(o, H, W, target)
        with torch.inference_mode():
            for r in predictor.propagate_in_video(session_id=sid, propagation_direction="forward",
                                                  start_frame_idx=0, max_frame_num_to_track=len(frames)):
                t = int(r["frame_index"])
                if 0 <= t < len(frames):
                    masks[t] = extract_mask(r["outputs"], H, W, target)
    finally:
        if sid is not None:
            predictor.close_session(sid)
        predictor.shutdown()

    recs = []
    for t, fp in enumerate(frames):
        m = masks.get(t, np.zeros((H, W), np.uint8))
        Image.fromarray(m).save(out_dir / f"mask_{fp.stem}.png")
        ys, xs = np.nonzero(m)
        rec = {"frame": t, "valid": bool(len(xs)), "rule": "video_tracking"}
        if len(xs):
            rec["box"] = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        recs.append(rec)
    (out_dir / "boxes.json").write_text(json.dumps({"video": a.video, "width": W, "height": H,
                                                    "prompt": a.prompt, "frames": recs}, indent=1))
    print(f"Saved {out_dir}  valid={np.mean([r['valid'] for r in recs]):.3f}")


if __name__ == "__main__":
    main()
