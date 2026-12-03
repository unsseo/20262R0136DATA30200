"""Self-check of results/<video>.json + .glb against README §5, plus interaction diagnostics.

Format: shapes, finite values, num_frames, MANO forward reproduces vertices/joints,
GLB single closed mesh, <=10k faces / 30k vertices, centroid < 1 mm, bbox diag 0.01-1 m.
Interaction (diagnostic only; the grader's metric is not published): per frame, the
deepest hand-vertex penetration into the object and the hand-object gap.

.venv-sam3d/bin/python tools/check_results.py --video easy_02
"""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
for _n, _v in {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}.items():
    if _n not in np.__dict__:
        setattr(np, _n, _v)

import open3d as o3d  # noqa: E402
import smplx  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"easy_01": 131, "easy_02": 451, "normal_01": 321, "normal_02": 331, "hard_01": 601, "hard_02": 481}


def rot6d_to_R(x):
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    a = p.parse_args()
    d = json.load(open(ROOT / "results" / f"{a.video}.json"))
    mesh = trimesh.load(ROOT / "results" / d["object"]["mesh"], force="mesh")
    F = d["num_frames"]
    checks = {}

    checks["num_frames"] = F == EXPECTED.get(a.video, F) == len(list((ROOT / "data" / a.video / "frames").glob("*.jpg")))
    shapes = {"intrinsics": (3, 3), "mano.pose": (F, 48), "mano.transl": (F, 3), "mano.betas": (10,),
              "mano.vertices": (F, 778, 3), "mano.joints": (F, 16, 3), "object.rot6d": (F, 6), "object.transl": (F, 3)}
    arr = {}
    for k, s in shapes.items():
        g, n = k.split(".") if "." in k else (k, None)
        arr[k] = np.asarray(d[g][n] if n else d[g], np.float64)
        checks[f"shape {k}"] = arr[k].shape == s and np.isfinite(arr[k]).all()

    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    pose = torch.as_tensor(arr["mano.pose"], dtype=torch.float32)
    out = mano(global_orient=pose[:, :3], hand_pose=pose[:, 3:],
               betas=torch.as_tensor(arr["mano.betas"], dtype=torch.float32)[None].expand(F, -1),
               transl=torch.as_tensor(arr["mano.transl"], dtype=torch.float32))
    err_v = np.abs(out.vertices.detach().numpy() - arr["mano.vertices"]).max()
    err_j = np.abs(out.joints.detach().numpy() - arr["mano.joints"]).max()
    checks["mano forward matches (<1e-4)"] = bool(err_v < 1e-4 and err_j < 1e-4)

    diag = float(np.linalg.norm(mesh.extents))
    checks["glb faces<=10000"] = len(mesh.faces) <= 10000
    checks["glb vertices<=30000"] = len(mesh.vertices) <= 30000
    checks["glb centroid<1mm"] = bool(np.abs(mesh.centroid).max() < 1e-3)
    checks["glb bbox diag 0.01-1m"] = 0.01 <= diag <= 1.0
    checks["glb single part"] = len(mesh.split(only_watertight=False)) == 1
    checks["glb watertight"] = bool(mesh.is_watertight)
    checks["glb size<50MB"] = (ROOT / "results" / d["object"]["mesh"]).stat().st_size < 50e6

    # interaction diagnostics in the object frame
    R = rot6d_to_R(arr["object.rot6d"])
    t = arr["object.transl"]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                  o3d.utility.Vector3iVector(mesh.faces))))
    pen, gap = np.zeros(F), np.zeros(F)
    for f in range(F):
        Xo = (arr["mano.vertices"][f] - t[f]) @ R[f]  # camera -> object frame
        sd = scene.compute_signed_distance(o3d.core.Tensor(Xo.astype(np.float32))).numpy()
        pen[f] = max(0.0, -sd.min())
        gap[f] = max(0.0, sd.min())
    obj_speed = np.linalg.norm(np.diff(t, axis=0), axis=1)
    J = arr["mano.joints"]
    hand_acc = np.linalg.norm(J[2:] - 2 * J[1:-1] + J[:-2], axis=-1).mean() * 1000      # mm/frame^2
    obj_acc = np.linalg.norm(t[2:] - 2 * t[1:-1] + t[:-2], axis=-1).mean() * 1000
    dR = np.einsum("fji,fjk->fik", R[:-1], R[1:])
    rot_step = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))

    for k, v in checks.items():
        print(f"[{'OK' if v else 'FAIL'}] {k}")
    print(f"mano max err verts {err_v:.2e} joints {err_j:.2e}")
    print(f"object: {len(mesh.vertices)} v, {len(mesh.faces)} f, extents {np.round(mesh.extents * 100, 1)} cm")
    print(f"interaction: penetration >5mm in {np.mean(pen > 0.005):.0%} frames (median {np.median(pen) * 1000:.1f} mm, "
          f"max {pen.max() * 1000:.1f} mm); contact (<5mm) in {np.mean((gap < 0.005)):.0%} frames")
    print(f"object translation step: median {np.median(obj_speed) * 1000:.1f} mm, max {obj_speed.max() * 1000:.1f} mm; "
          f"rotation step median {np.median(rot_step):.2f} deg, max {rot_step.max():.1f} deg")
    print(f"jitter: hand joint acceleration {hand_acc:.2f} mm/frame^2, object acceleration {obj_acc:.2f} mm/frame^2")
    out_dir = ROOT / "outputs" / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"checks": {k: bool(v) for k, v in checks.items()},
               "hand_acc_mm": float(hand_acc), "obj_acc_mm": float(obj_acc),
               "rot_step_max_deg": float(rot_step.max()), "pen_gt5mm": float(np.mean(pen > 0.005)),
               "contact_lt5mm": float(np.mean(gap < 0.005)),
               "penetration_m": np.round(pen, 4).tolist(), "gap_m": np.round(gap, 4).tolist()},
              open(out_dir / f"{a.video}_check.json", "w"))


if __name__ == "__main__":
    main()
