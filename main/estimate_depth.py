"""
STEP 2: metric depth + camera intrinsics with MoGe (fixed camera). Default MoGe-3
(Ruicheng/moge-3-vitl, the model recommended by the course); --version v2 uses MoGe-2.

1. FoV: MoGe on every --fov-stride-th frame, median horizontal FoV -> one K.
2. Depth: MoGe on all frames with that FoV fixed (metric, meters).
3. Temporal consistency: the camera is static, so per-frame depth scale is aligned to
   the per-pixel median depth on static pixels (not hand, not object).

Output: outputs/moge/<video>/
  intrinsics.json            {"K": 3x3 pixels, "fov_x_deg", ...}
  depth/<frame>.png          uint16 millimeters (0 = invalid), FoundationPose format
  depth_scale.json           per-frame alignment factors (diagnostic)
Run with .venv-moge:
  .venv-moge/bin/python main/estimate_depth.py --video easy_02
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"v3": "Ruicheng/moge-3-vitl", "v2": "Ruicheng/moge-2-vitl-normal"}


def load_mask(path, shape):
    return np.array(Image.open(path)) > 0 if path.exists() else np.zeros(shape, bool)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--fov-stride", type=int, default=10)
    p.add_argument("--version", choices=list(MODELS), default="v3")
    p.add_argument("--out", default="moge", help="output folder under outputs/")
    a = p.parse_args()

    from moge.model import import_model_class_by_version
    MoGeModel = import_model_class_by_version(a.version)
    MODEL_ID = MODELS[a.version]

    frames = sorted((ROOT / "data" / a.video / "frames").glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(a.video)
    out = ROOT / "outputs" / a.out / a.video
    (out / "depth").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    model = MoGeModel.from_pretrained(MODEL_ID).cuda().eval()

    def infer(fp, fov_x=None):
        img = np.array(Image.open(fp).convert("RGB"))
        x = torch.tensor(img / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
        o = model.infer(x, fov_x=fov_x, use_fp16=True)
        return {k: v.float().cpu().numpy() for k, v in o.items() if torch.is_tensor(v)}

    # 1) one FoV for the whole (static-camera) video
    W, H = Image.open(frames[0]).size
    fovs = []
    for fp in frames[:: a.fov_stride]:
        k = infer(fp)["intrinsics"]  # normalized: fx / W, fy / H
        fovs.append(np.degrees(2 * np.arctan(0.5 / k[0, 0])))
    fov_x = float(np.median(fovs))
    fx = 0.5 * W / np.tan(np.radians(fov_x) / 2)
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]])  # square pixels, centered
    print(f"fov_x median {fov_x:.2f} deg (std {np.std(fovs):.2f}, n={len(fovs)})  fx={fx:.1f}px", flush=True)

    # 2) metric depth per frame with the FoV fixed
    depths, valids = [], []
    for i, fp in enumerate(frames):
        o = infer(fp, fov_x=fov_x)
        d = o["depth"]
        v = o["mask"] > 0.5 if "mask" in o else np.isfinite(d)
        v &= np.isfinite(d) & (d > 0)
        depths.append(np.where(v, d, 0).astype(np.float32))
        valids.append(v)
        if i % 50 == 0:
            print(f"[{i + 1}/{len(frames)}] median depth {np.median(d[v]):.3f} m", flush=True)
    D, Vd = np.stack(depths), np.stack(valids)

    # 3) align per-frame scale on static pixels
    dyn = np.stack([
        load_mask(ROOT / "outputs" / "sam3_hand" / a.video / f"mask_{fp.stem}.png", (H, W))
        | load_mask(ROOT / "outputs" / "sam3_tracking" / a.video / f"mask_{fp.stem}.png", (H, W))
        for fp in frames])
    static = Vd & ~dyn
    ref = np.nanmedian(np.where(static, D, np.nan), axis=0)
    scales = []
    for t in range(len(frames)):
        m = static[t] & np.isfinite(ref)
        s = float(np.median(ref[m] / D[t][m])) if m.sum() > 1000 else 1.0
        scales.append(s)
        D[t] *= s
    for t, fp in enumerate(frames):
        mm = np.clip(np.round(D[t] * 1000), 0, 65535).astype(np.uint16)
        Image.fromarray(mm).save(out / "depth" / f"{fp.stem}.png")

    (out / "intrinsics.json").write_text(json.dumps({
        "K": K.round(4).tolist(), "fov_x_deg": fov_x, "fov_x_std_deg": float(np.std(fovs)),
        "width": W, "height": H, "model": MODEL_ID}, indent=2))
    (out / "depth_scale.json").write_text(json.dumps({
        "scale_per_frame": np.round(scales, 5).tolist(),
        "scale_min": float(np.min(scales)), "scale_max": float(np.max(scales))}, indent=1))
    print(f"scale align range [{min(scales):.3f}, {max(scales):.3f}]  saved {out}")


if __name__ == "__main__":
    main()
