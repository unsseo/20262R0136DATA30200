"""
Metric scale of the SAM 3D mesh from MoGe-2 metric depth (no hand-set size).

For frames where the object is not touched (object mask and dilated hand mask do not
overlap), the object's mask pixels are back-projected with the MoGe-2 depth and K.
Area matching: the visible area of the object on its fitted plane,
  A_obs = sum over mask pixels of z^2 cos(a) / (f^2 |n . d|)   (pixel footprint on the plane)
is compared with the area of the normalized mesh projected along its thinnest axis,
A_mesh; scale = sqrt(A_obs / A_mesh), median over frames. Unlike extents, the area is
not biased by thin parts (handle) or by eroding the mask edge. Assumes a flat object
seen from one side (true for the racket); robust-extent ratios are kept as a check.

Output: outputs/sam3d/<video>/mesh_<frame>_refined_metric.glb (+ scale.json)
Run with .venv-sam3d:
  .venv-sam3d/bin/python main/scale_object.py --video easy_02 --frame 170
"""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


def robust_extents(P, lo=2, hi=98):
    P = P - np.median(P, 0)
    _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    Q = P @ Vt.T
    return np.percentile(Q, hi, 0) - np.percentile(Q, lo, 0)  # sorted by variance


def mesh_projected_area(mesh, res=2000):
    """Area of the mesh silhouette seen along its thinnest OBB axis (rasterized)."""
    T = np.linalg.inv(mesh.bounding_box_oriented.primitive.transform)
    V = trimesh.transform_points(mesh.vertices, T)
    ext = np.ptp(V, 0)
    keep = np.argsort(ext)[::-1][:2]  # drop the thinnest axis
    P = V[:, keep]
    lo, size = P.min(0), np.ptp(P, 0).max() * 1.02
    px = (P - lo) / size * res
    img = Image.new("L", (res + 2, res + 2), 0)
    draw = ImageDraw.Draw(img)
    for f in mesh.faces:
        draw.polygon([tuple(px[i]) for i in f], fill=255)
    return (np.array(img) > 0).sum() * (size / res) ** 2


def observed_area(P, K):
    """Sum of pixel footprints on the PCA plane of the back-projected points."""
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    d = P / np.linalg.norm(P, axis=1, keepdims=True)
    cos_n = np.abs(d @ n)
    a = P[:, 2] ** 2 * d[:, 2] / (K[0, 0] * K[1, 1] * np.maximum(cos_n, 0.2))
    return float(a.sum()), float(np.median(cos_n))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--frame", type=int, default=170, help="SAM 3D mesh frame")
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--moge", default="moge", help="depth folder under outputs/")
    p.add_argument("--dry-run", action="store_true", help="print the scale, write nothing")
    a = p.parse_args()

    mesh_dir = ROOT / "outputs" / "sam3d" / a.video
    mesh = trimesh.load(mesh_dir / f"mesh_{a.frame:06d}_refined_norm.glb", force="mesh")
    obb = np.sort(mesh.bounding_box_oriented.primitive.extents)[::-1]
    A_mesh = mesh_projected_area(mesh)

    moge = ROOT / "outputs" / a.moge / a.video
    K = np.array(json.loads((moge / "intrinsics.json").read_text())["K"])
    frames = sorted((ROOT / "data" / a.video / "frames").glob("*.jpg"))

    ratios = []
    for fp in frames:
        om = np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / a.video / f"mask_{fp.stem}.png")) > 0
        hp = ROOT / "outputs" / "sam3_hand" / a.video / f"mask_{fp.stem}.png"
        hm = np.array(Image.open(hp)) > 0 if hp.exists() else np.zeros_like(om)
        if om.sum() < 500 or (ndimage.binary_dilation(hm, iterations=3) & om).any():
            continue  # too small or touched/occluded by the hand
        d = np.array(Image.open(moge / "depth" / f"{fp.stem}.png")).astype(np.float64) / 1000
        d = ndimage.median_filter(d, 5)  # suppress flying pixels at the mask edge
        m = om & (d > 0)
        v, u = np.nonzero(m)
        z = d[v, u]
        P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
        A_obs, cos_n = observed_area(P, K)
        inner = ndimage.binary_erosion(om, iterations=3) & (d > 0)
        vi, ui = np.nonzero(inner)
        zi = d[vi, ui]
        e = robust_extents(np.stack([(ui - K[0, 2]) * zi / K[0, 0], (vi - K[1, 2]) * zi / K[1, 1], zi], 1))
        ratios.append([np.sqrt(A_obs / A_mesh), e[0] / obb[0], e[1] / obb[1], cos_n, int(fp.stem)])
        if len(ratios) >= a.max_frames:
            break

    if not ratios:
        raise RuntimeError("no untouched frames with a usable object mask")
    R = np.array(ratios)
    scale = float(np.median(R[:, 0]))
    if a.dry_run:
        print(f"scale {scale:.5f} (std {np.std(R[:, 0]):.5f}, {len(R)} frames) -> extents "
              f"{np.round(obb * scale * 100, 1)} cm")
        return
    out = mesh.copy()
    out.apply_scale(scale)
    out.apply_translation(-out.centroid)
    out_path = mesh_dir / f"mesh_{a.frame:06d}_refined_metric.glb"
    out.export(out_path)
    info = {
        "scale": scale, "method": "area", "scale_std": float(np.std(R[:, 0])),
        "frames_used": R[:, 4].astype(int).tolist(),
        "check_extent_ratio_long": float(np.median(R[:, 1])),
        "check_extent_ratio_short": float(np.median(R[:, 2])),
        "median_view_cos": float(np.median(R[:, 3])),
        "mesh_projected_area_norm": A_mesh,
        "metric_obb_extents_m": np.round(obb * scale, 4).tolist(),
        "centroid_check_m": np.round(trimesh.load(out_path, force="mesh").centroid, 6).tolist(),
    }
    (mesh_dir / "scale.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
