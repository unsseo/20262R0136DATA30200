"""Render a raw and a refined mesh side by side (3 views + a cross-section).

.venv-sam3d/bin/python tools/mesh_compare.py \
    --raw outputs/sam3d/easy_02/mesh_000170_raw.glb \
    --refined outputs/sam3d/easy_02/mesh_000170_refined_norm.glb \
    --out outputs/sam3d/easy_02/mesh_000170_compare.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

VIEWS = [("front (+z)", 90, -90), ("side (+x)", 0, 0), ("top (-y)", 0, -90)]
LIGHT = np.array([0.3, -0.4, 0.85]) / np.linalg.norm([0.3, -0.4, 0.85])


def draw(ax, mesh, elev, azim, title):
    tri = mesh.vertices[mesh.faces]
    shade = 0.35 + 0.65 * np.clip(mesh.face_normals @ LIGHT, 0, 1)
    colors = np.c_[np.outer(shade, [0.55, 0.7, 0.9]), np.ones(len(shade))]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, linewidths=0))
    lo, hi = mesh.bounds
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
    ax.set_title(title, fontsize=9)


def section(ax, mesh, y, title):
    sec = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    if sec is not None:
        for e in sec.discrete:
            ax.plot(e[:, 0], e[:, 2], lw=1)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9)
    ax.set_xlabel("x"); ax.set_ylabel("z")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--refined", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    raw = trimesh.load(a.raw, force="mesh")
    ref = trimesh.load(a.refined, force="mesh")
    # Cut through the widest part of the object (same physical place in both meshes).
    y_raw = raw.bounds[0][1] + 0.3 * raw.extents[1]
    y_ref = ref.bounds[0][1] + 0.3 * ref.extents[1]

    fig = plt.figure(figsize=(16, 8))
    for row, (m, name, y) in enumerate([(raw, "raw", y_raw), (ref, "refined", y_ref)]):
        n_parts = len(m.split(only_watertight=False))
        label = f"{name}: {len(m.faces):,} faces, {n_parts} part(s)"
        for col, (vt, el, az) in enumerate(VIEWS):
            draw(fig.add_subplot(2, 4, row * 4 + col + 1, projection="3d"), m, el, az, f"{label}\n{vt}")
        section(fig.add_subplot(2, 4, row * 4 + 4), m, y, f"{name}: cross-section at 30% length")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("Saved:", a.out)


if __name__ == "__main__":
    main()
