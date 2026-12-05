"""Grasp diagnostics: in frames where the SAM3 hand and object masks touch (contact frames),
is the object actually held? A frame counts as a grasp when the thumb tip AND at least one
other fingertip are within --tol mm of the object surface (opposing contact).

.venv-sam3d/bin/python tools/grasp_check.py easy_01 normal_01 hard_01 [--tol 10]
-> prints contact/grasp ratios and the longest no-grasp segments, saves outputs/export/<v>_grasp.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
TIPS = {"thumb": 745, "index": 317, "middle": 444, "ring": 556, "pinky": 673}


def rot6d_to_R(x):
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], 1)


def segments(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--tol", type=float, default=10.0, help="mm")
    a = ap.parse_args()
    for v in a.videos:
        d = json.load(open(ROOT / "results" / f"{v}.json"))
        mesh = trimesh.load(ROOT / "results" / d["object"]["mesh"], force="mesh")
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))))
        V = np.asarray(d["mano"]["vertices"])
        R, t = rot6d_to_R(np.asarray(d["object"]["rot6d"])), np.asarray(d["object"]["transl"])
        F = len(V)
        tipd = np.zeros((F, 5))
        contact = np.zeros(F, bool)
        for f in range(F):
            Xo = (V[f, list(TIPS.values())] - t[f]) @ R[f]
            tipd[f] = np.abs(scene.compute_signed_distance(o3d.core.Tensor(Xo.astype(np.float32))).numpy()) * 1000
            om = np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / v / f"mask_{f:06d}.png")) > 0
            hm = np.array(Image.open(ROOT / "outputs" / "sam3_hand" / v / f"mask_{f:06d}.png")) > 0
            contact[f] = (ndimage.binary_dilation(hm, iterations=5) & om).any()
        thumb = tipd[:, 0] < a.tol
        other = (tipd[:, 1:] < a.tol).any(1)
        grasp = thumb & other
        lost = contact & ~grasp
        segs = sorted([s for s in segments(lost) if s[1] - s[0] >= 4], key=lambda s: s[0] - s[1])
        print(f"== {v}: contact frames {contact.sum()}, grasped {(grasp & contact).sum()} "
              f"({(grasp & contact).sum() / max(contact.sum(), 1):.0%}), not grasped {lost.sum()}")
        print(f"   in contact frames: thumb touching {thumb[contact].mean():.0%}, another finger {other[contact].mean():.0%}")
        for s0, s1 in segs[:6]:
            print(f"   no-grasp {s0}-{s1} ({s1 - s0 + 1} f): median tip dist thumb {np.median(tipd[s0:s1 + 1, 0]):.0f} mm, "
                  f"best other {np.median(tipd[s0:s1 + 1, 1:].min(1)):.0f} mm")
        (ROOT / "outputs" / "export").mkdir(parents=True, exist_ok=True)
        json.dump({"contact": contact.tolist(), "grasp": grasp.tolist(), "tip_dist_mm": np.round(tipd, 1).tolist()},
                  open(ROOT / "outputs" / "export" / f"{v}_grasp.json", "w"))


if __name__ == "__main__":
    main()
