"""Compare per-frame (sam3_hand_perframe, or sam3_hand before the switch) and
video-tracked (sam3_hand_track) hand masks.

Temporal consistency without ground truth: IoU of consecutive masks (low = jump/flicker),
box-center jumps, area variation, and agreement between the two methods.

.venv-sam3d/bin/python tools/compare_hand_masks.py easy_01 easy_02 ...
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(src, vid):
    files = sorted((ROOT / "outputs" / src / vid).glob("mask_*.png"))
    return np.stack([np.array(Image.open(f)) > 0 for f in files])


def iou(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 1.0


def stats(M):
    cons = np.array([iou(M[i], M[i + 1]) for i in range(len(M) - 1)])
    area = M.reshape(len(M), -1).sum(1)
    cen = np.array([np.argwhere(m).mean(0) if m.any() else [np.nan, np.nan] for m in M])
    jump = np.linalg.norm(np.diff(cen, axis=0), axis=1)
    return {"empty": int((area == 0).sum()), "consec_iou_mean": cons.mean(), "consec_iou<0.5": int((cons < 0.5).sum()),
            "center_jump>20px": int(np.nansum(jump > 20)), "area_cv": area.std() / max(area.mean(), 1)}


for vid in sys.argv[1:]:
    per_frame_src = "sam3_hand_perframe" if (ROOT / "outputs" / "sam3_hand_perframe" / vid).exists() else "sam3_hand"
    A, B = load(per_frame_src, vid), load("sam3_hand_track", vid)
    agree = np.mean([iou(a, b) for a, b in zip(A, B)])
    print(f"== {vid}  agreement IoU {agree:.3f}")
    for name, M in [("per-frame", A), ("tracking ", B)]:
        s = stats(M)
        print(f"  {name}: empty {s['empty']:3d}  consecIoU {s['consec_iou_mean']:.3f}  "
              f"consec<0.5 {s['consec_iou<0.5']:3d}  jump>20px {s['center_jump>20px']:3d}  areaCV {s['area_cv']:.2f}")
