"""9-panel multi-view video of a result (3x3), fixed framing over the whole video.

  1 input + perspective overlay   2 camera view (ortho)     3 top
  4 front-left 45 deg             5 left side               6 right side
  7 front-right 45 deg            8 back (behind the scene) 9 oblique: right, from above

Camera frame (OpenCV): +x right, +y down, +z forward. Every orthographic view shares one
scale and centre, so the global motion of the hand and the object is visible.

.venv-fpose/bin/python tools/render_multiview.py easy_01 normal_01 hard_01 [--size 320]
-> outputs/render/<video>_multiview.mp4
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)
from mesh_view import look_at, render  # noqa: E402
from overlay import load_result  # noqa: E402
from render_views import HAND_RGB, OBJ_RGB, front, hand_faces  # noqa: E402

s2, s3 = 1 / np.sqrt(2), 1 / np.sqrt(3)
UP = [0, -1, 0]
VIEWS = [  # (title, view rotation) ; forward = viewing direction in camera coordinates
    ("camera view", look_at([0, 0, 1], UP)),
    ("top (camera at bottom)", look_at([0, 1, 0], [0, 0, 1])),
    ("front-left 45", look_at([s2, 0, s2], UP)),
    ("left side", look_at([1, 0, 0], UP)),
    ("right side", look_at([-1, 0, 0], UP)),
    ("front-right 45", look_at([-s2, 0, s2], UP)),
    ("back", look_at([0, 0, -1], UP)),
    ("oblique: right, above", look_at([-s3, s3, s3], UP)),
]
_G = {}


def init(r, hf, centre, scale, size):
    _G.update(r=r, hf=hf, centre=centre, scale=scale, size=size)


def work(t):
    r, hf, size = _G["r"], _G["hf"], _G["size"]
    meshes = [(r["obj_verts"] @ r["R"][t].T + r["t"][t], r["obj_faces"], OBJ_RGB),
              (r["hand_verts"][t], hf, HAND_RGB)]
    src = Image.open(ROOT / "data" / r["video_id"] / "frames" / f"{t:06d}.jpg").convert("RGB")
    p0 = front(src, meshes, r["K"])
    W, H = p0.size
    side = min(W, H)
    p0 = p0.crop(((W - side) // 2, (H - side) // 2, (W + side) // 2, (H + side) // 2)).resize((size, size))
    ImageDraw.Draw(p0).text((5, 4), f"{r['video_id']} t={t}  input + overlay", fill=(255, 255, 255))
    panels = [p0]
    for title, R in VIEWS:
        p = render(meshes, R, _G["centre"], _G["scale"], size)
        d = ImageDraw.Draw(p)
        d.text((5, 4), title, fill=(255, 255, 255))
        bar = 0.1 * _G["scale"]  # 10 cm
        d.line([(8, size - 10), (8 + bar, size - 10)], fill=(200, 200, 200), width=2)
        d.text((12 + bar, size - 18), "10 cm", fill=(200, 200, 200))
        panels.append(p)
    sheet = Image.new("RGB", (3 * size, 3 * size))
    for i, p in enumerate(panels):
        sheet.paste(p, (i % 3 * size, i // 3 * size))
    return np.asarray(sheet)


def make(video, size, workers):
    r = load_result(f"results/{video}.json")
    hf = hand_faces()
    obj = r["obj_verts"] @ r["R"].transpose(0, 2, 1) + r["t"][:, None]
    pts = np.concatenate([obj, r["hand_verts"]], 1).reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo) / 2  # fits every view direction
    scale = 0.95 * size / (2 * radius)
    out = ROOT / "outputs" / "render" / f"{video}_multiview.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(out, fps=30, quality=8, macro_block_size=8)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(r, hf, centre, scale, size)) as ex:
        for fr in ex.map(work, range(r["F"]), chunksize=8):
            w.append_data(fr)
    w.close()
    print("wrote", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    for v in a.videos:
        make(v, a.size, a.workers)


if __name__ == "__main__":
    main()
