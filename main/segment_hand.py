"""
Hand masks + boxes with SAM3 (text prompt "hand"), used as the hand detector for HaPTIC.

When several hands are detected, the one closest to the object mask is kept (the
hand that interacts with the object); without an object mask, the one closest to
the previous frame's choice. No per-video parameters.

Input : data/<video>/frames/*.jpg, outputs/sam3_tracking/<video>/mask_*.png (object)
Output: outputs/sam3_hand/<video>/mask_<frame>.png, boxes.json
Run with .venv-sam3:
  .venv-sam3/bin/python main/segment_hand.py --video easy_02
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "submodules" / "sam3" / "checkpoints" / "sam3.pt"


def box_distance(box, mask):
    """Pixel distance from a box to the nearest mask pixel (0 if they overlap)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = box
    dx = np.maximum(np.maximum(x0 - xs, xs - x1), 0)
    dy = np.maximum(np.maximum(y0 - ys, ys - y1), 0)
    return float(np.sqrt(dx ** 2 + dy ** 2).min())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--prompt", default="hand")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--object-masks", default="sam3_tracking")
    a = p.parse_args()

    frames = sorted((ROOT / "data" / a.video / "frames").glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"no frames for {a.video}")
    obj_dir = ROOT / "outputs" / a.object_masks / a.video
    out_dir = ROOT / "outputs" / "sam3_hand" / a.video
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_sam3_image_model(checkpoint_path=str(CHECKPOINT), load_from_HF=False,
                                   device="cuda", eval_mode=True, compile=False)
    proc = Sam3Processor(model, confidence_threshold=a.threshold)

    records, prev_center = [], None
    for i, fp in enumerate(frames):
        image = Image.open(fp).convert("RGB")
        W, H = image.size
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_text_prompt(state=proc.set_image(image), prompt=a.prompt)

        boxes = st["boxes"].float().cpu().numpy() if len(st["boxes"]) else np.zeros((0, 4))
        scores = st["scores"].float().cpu().numpy() if len(st["scores"]) else np.zeros(0)
        masks = st["masks"].squeeze(1).cpu().numpy() if len(st["masks"]) else np.zeros((0, H, W), bool)

        obj_path = obj_dir / f"mask_{fp.stem}.png"
        obj = np.array(Image.open(obj_path)) > 0 if obj_path.exists() else np.zeros((H, W), bool)

        pick, reason = None, "none"
        if len(boxes):
            d_obj = [box_distance(b, obj) for b in boxes]
            if obj.any():
                pick, reason = int(np.argmin(d_obj)), "nearest_object"
            elif prev_center is not None:
                c = (boxes[:, :2] + boxes[:, 2:]) / 2
                pick, reason = int(np.argmin(np.linalg.norm(c - prev_center, axis=1))), "nearest_previous"
            else:
                pick, reason = int(np.argmax(scores)), "max_score"

        mask = np.zeros((H, W), np.uint8)
        rec = {"frame": i, "valid": pick is not None, "num_detections": int(len(boxes)), "rule": reason}
        if pick is not None:
            mask = masks[pick].astype(np.uint8) * 255
            ys, xs = np.nonzero(mask)
            # tight box of the mask (SAM3's box can include the forearm edge less tightly)
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else boxes[pick].tolist()
            rec.update(box=box, score=float(scores[pick]))
            prev_center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        Image.fromarray(mask).save(out_dir / f"mask_{fp.stem}.png")
        records.append(rec)
        if i % 25 == 0 or i == len(frames) - 1:
            print(f"[{i + 1}/{len(frames)}] dets={len(boxes)} rule={reason}", flush=True)

    (out_dir / "boxes.json").write_text(json.dumps({"video": a.video, "width": W, "height": H,
                                                    "prompt": a.prompt, "frames": records}, indent=1))
    valid = np.mean([r["valid"] for r in records])
    print(f"Saved {out_dir}  valid={valid:.3f}")


if __name__ == "__main__":
    main()
