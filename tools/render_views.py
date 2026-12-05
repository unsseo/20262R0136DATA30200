"""Front-view and side-view rendering videos of a result (submission deliverables).

  front: hand (cyan) and object (green) meshes rendered with the estimated camera K over the
         input frame; both meshes are depth-sorted together, so occlusions are correct.
  side : orthographic view from the right (the same view definition as tools/mesh_view.py),
         depth runs left to right. The framing is FIXED over the whole video (unlike
         mesh_view.py, which follows the hand and object), so the global motion is visible;
         --follow restores the per-frame framing.

Files are read exactly as the grader reads them (tools/overlay.py load_result).
.venv-fpose/bin/python tools/render_views.py --video_id easy_02 [--workers 6]
-> outputs/render/<video>_front.mp4, outputs/render/<video>_side.mp4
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
from mesh_view import VIEWS, framing, render  # noqa: E402
from overlay import load_result, project  # noqa: E402

OBJ_RGB, HAND_RGB = np.array([40, 230, 90]), np.array([90, 210, 255])
_R = {}


def hand_faces():
    import inspect
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for n, v in {"bool": bool, "int": int, "float": float, "complex": complex, "object": object,
                 "unicode": str, "str": str}.items():
        if n not in np.__dict__:
            setattr(np, n, v)
    import smplx
    return np.asarray(smplx.MANO("mano_models", is_rhand=True, use_pca=False, flat_hand_mean=True).faces)


def front(img, meshes, K, alpha=0.6):
    """Perspective painter's algorithm over the frame, faces of all meshes sorted together."""
    polys, depth, cols = [], [], []
    for X, faces, rgb in meshes:
        uv, ok = project(X, K)
        tri = X[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        c = tri.mean(1)
        shade = 0.3 + 0.7 * np.abs((n * (-c / np.linalg.norm(c, axis=1, keepdims=True))).sum(1))
        keep = ok[faces].all(1)
        polys.append(uv[faces][keep])
        depth.append(c[keep, 2])
        cols.append((rgb * shade[keep, None]).astype(int))
    polys, depth, cols = np.concatenate(polys), np.concatenate(depth), np.concatenate(cols)
    layer, mask = Image.new("RGB", img.size), Image.new("L", img.size, 0)
    dl, dm = ImageDraw.Draw(layer), ImageDraw.Draw(mask)
    for i in np.argsort(-depth):
        p = [tuple(q) for q in polys[i]]
        dl.polygon(p, fill=tuple(cols[i]))
        dm.polygon(p, fill=255)
    return Image.composite(Image.blend(img, layer, alpha), img, mask)


def work(t):
    r, hf, centre, extent, size = _R["r"], _R["hf"], _R["centre"], _R["extent"], _R["size"]
    meshes = [(r["obj_verts"] @ r["R"][t].T + r["t"][t], r["obj_faces"], OBJ_RGB),
              (r["hand_verts"][t], hf, HAND_RGB)]
    src = Image.open(ROOT / "data" / r["video_id"] / "frames" / f"{t:06d}.jpg").convert("RGB")
    f = front(src, meshes, r["K"])
    ImageDraw.Draw(f).text((6, 4), f"{r['video_id']}  t={t}  front", fill=(255, 255, 255))
    s = render(meshes, VIEWS["side"], centre[t], 0.85 * size / extent[t], size)
    ImageDraw.Draw(s).text((6, 4), f"{r['video_id']}  t={t}  side (camera on the left)", fill=(255, 255, 255))
    return np.asarray(f), np.asarray(s)


def init(r, hf, centre, extent, size):
    _R.update(r=r, hf=hf, centre=centre, extent=extent, size=size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_id", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--follow", action="store_true", help="per-frame framing (hides global motion)")
    a = ap.parse_args()
    r = load_result(f"results/{a.video_id}.json")
    hf = hand_faces()
    centre, extent = framing(r)
    if not a.follow:
        obj = r["obj_verts"] @ r["R"].transpose(0, 2, 1) + r["t"][:, None]
        pts = np.concatenate([obj, r["hand_verts"]], 1).reshape(-1, 3)
        lo, hi = pts.min(0), pts.max(0)
        centre = np.tile((lo + hi) / 2, (r["F"], 1))
        extent = np.full(r["F"], (hi - lo).max())
    out = ROOT / "outputs" / "render"
    out.mkdir(parents=True, exist_ok=True)
    wf = imageio.get_writer(out / f"{a.video_id}_front.mp4", fps=30, quality=8, macro_block_size=8)
    ws = imageio.get_writer(out / f"{a.video_id}_side.mp4", fps=30, quality=8, macro_block_size=8)
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(r, hf, centre, extent, a.size)) as ex:
        for f, s in ex.map(work, range(r["F"]), chunksize=8):
            wf.append_data(f)
            ws.append_data(s)
    wf.close()
    ws.close()
    print("wrote", out / f"{a.video_id}_front.mp4", out / f"{a.video_id}_side.mp4")


if __name__ == "__main__":
    main()
