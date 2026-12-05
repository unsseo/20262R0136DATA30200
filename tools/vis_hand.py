"""STEP 5: visualize the HaPTIC hand result (outputs/haptic/<video>/hand.npz).

Video panels: input | MANO mesh + 21-joint skeleton on the frame | side view (from +x) |
top view (from -y), side/top in camera coordinates with a fixed scale and a fading
wrist trail. Uses the drawing conventions of tools/overlay.py.

.venv-sam3d/bin/python tools/vis_hand.py --video easy_02
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from overlay import BONES, FINGER_COLORS, MANO_TO_OPENPOSE, TIP_VERTS, project  # noqa: E402

HAND_RGB = np.array([90, 230, 255])


def joints21(verts, joints16):
    return np.concatenate([joints16, verts[:, TIP_VERTS]], 1)[:, MANO_TO_OPENPOSE]


def draw_mesh(img, X, faces, K, alpha=0.5):
    uv, ok = project(X, K)
    tri = X[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = tri.mean(1)
    shade = 0.35 + 0.65 * np.abs((n * (-c / np.linalg.norm(c, axis=1, keepdims=True))).sum(1))
    layer, mask = Image.new("RGB", img.size), Image.new("L", img.size, 0)
    dl, dm = ImageDraw.Draw(layer), ImageDraw.Draw(mask)
    order = np.argsort(-c[:, 2])
    for f in order[ok[faces].all(1)[order]]:
        poly = [tuple(p) for p in uv[faces[f]]]
        dl.polygon(poly, fill=tuple(int(v) for v in HAND_RGB * shade[f]))
        dm.polygon(poly, fill=255)
    return Image.composite(Image.blend(img, layer, alpha), img, mask)


def draw_skeleton(img, J2d, width=2):
    d = ImageDraw.Draw(img)
    for i, (a, b) in enumerate(BONES):
        d.line([tuple(J2d[a]), tuple(J2d[b])], fill=FINGER_COLORS[i // 4], width=width)
    for p in J2d:
        d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(255, 255, 255))
    return img


def ortho_panel(size, V, J, trail, axes, center, half, title):
    """Orthographic view: axes = (horizontal index, sign, vertical index, sign)."""
    W, H = size
    img = Image.new("RGB", size, (25, 25, 30))
    d = ImageDraw.Draw(img)
    hi, hs, vi, vs = axes
    s = min(W, H) / (2 * half)

    def to_px(P):
        return np.stack([W / 2 + hs * (P[:, hi] - center[hi]) * s,
                         H / 2 + vs * (P[:, vi] - center[vi]) * s], 1)

    tr = to_px(trail)
    for k in range(1, len(tr)):
        g = int(60 + 150 * k / len(tr))
        d.line([tuple(tr[k - 1]), tuple(tr[k])], fill=(g, g, 0), width=1)
    for p in to_px(V)[::3]:
        d.point(tuple(p), fill=tuple(int(v) for v in HAND_RGB))
    draw_skeleton(img, to_px(J), width=2)
    names = "xyz"
    d.text((6, 4), f"{title}  ({'+-'[hs < 0]}{names[hi]} right, {'+-'[vs < 0]}{names[vi]} down)", fill=(220, 220, 220))
    bar = 0.1 * s  # 10 cm scale bar
    d.line([(10, H - 12), (10 + bar, H - 12)], fill=(220, 220, 220), width=2)
    d.text((14 + bar, H - 20), "10 cm", fill=(220, 220, 220))
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--fps", type=int, default=30)
    a = p.parse_args()

    d = np.load(ROOT / "outputs" / "haptic" / a.video / "hand.npz")
    V, J16, K, faces = d["vertices"], d["joints"], d["K"], d["faces"]
    valid = d["valid"].astype(bool)
    J = joints21(V, J16)
    F = len(V)
    out_dir = ROOT / "outputs" / "haptic" / a.video
    frames_dir = ROOT / "data" / a.video / "frames"

    wrist = J[:, 0]
    center = wrist.mean(0)
    half = max(0.15, 0.6 * np.ptp(wrist, 0).max() + 0.12)

    tiles = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(F):
            img = Image.open(frames_dir / f"{t:06d}.jpg").convert("RGB")
            ov = draw_mesh(img.copy(), V[t], faces, K)
            uv, _ = project(J[t], K)
            ov = draw_skeleton(ov, uv)
            ImageDraw.Draw(ov).text((6, 4), f"t={t}  {'' if valid[t] else '(no hand box: interpolated)'}",
                                    fill=(255, 255, 255))
            side = ortho_panel(img.size, V[t], J[t], wrist[: t + 1], (2, 1, 1, 1), center, half, "side")
            top = ortho_panel(img.size, V[t], J[t], wrist[: t + 1], (0, 1, 2, -1), center, half, "top")
            W, H = img.size
            sheet = Image.new("RGB", (2 * W, 2 * H))
            for i, im in enumerate([img, ov, side, top]):
                sheet.paste(im, (i % 2 * W, i // 2 * H))
            sheet.save(f"{tmp}/{t:06d}.png")
            if t in np.linspace(0, F - 1, 8).astype(int):
                tiles.append(ov)
        mp4 = out_dir / "hand_vis.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{tmp}/%06d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], check=True)

    W, H = tiles[0].size
    grid = Image.new("RGB", (4 * W, 2 * H))
    for i, im in enumerate(tiles):
        grid.paste(im, (i % 4 * W, i // 4 * H))
    grid.save(out_dir / "hand_grid.jpg", quality=90)
    print("Saved:", mp4, out_dir / "hand_grid.jpg")


if __name__ == "__main__":
    main()
