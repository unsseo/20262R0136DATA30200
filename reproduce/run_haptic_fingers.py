"""Leaderboard ablation: restore the HaPTIC finger articulation in a finished result set.

For every video (same rule for all six): the 45 finger values of MANO pose are replaced by the
HaPTIC estimate; global orientation, translation and betas are kept, and vertices and joints are
recomputed with the course MANO settings. Penetration and contact are reported before and after.

.venv-fpose/bin/python reproduce/run_haptic_fingers.py \
    --source outputs/uniform_multiframe_constrained --output-dir outputs/uniform_haptic_fingers
"""

import argparse
import inspect
import json
import shutil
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

from run_leaderboard_ablations import ROOT, VIDEOS, package  # noqa: E402


def rot6d_to_R(x):
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], 1)


def penetration(result, glb):
    """Deepest hand-vertex penetration per frame (mm) and the 20-vertex mean gap per frame (mm)."""
    mesh = trimesh.load(glb, force="mesh")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    R = rot6d_to_R(np.array(result["object"]["rot6d"]))
    t = np.array(result["object"]["transl"])
    V = np.array(result["mano"]["vertices"])
    local = np.einsum("fij,fvi->fvj", R, V - t[:, None])  # R^T (x - t)
    sd = scene.compute_signed_distance(o3d.core.Tensor(local.reshape(-1, 3).astype(np.float32)))
    sd = sd.numpy().reshape(len(V), -1) * 1000
    return np.maximum(0, -sd.min(1)), np.sort(np.abs(sd), 1)[:, :20].mean(1)


def push_out(result, glb, frames, limits, max_shift_m, iterations=8):
    """Smallest rigid hand translation (camera frame) per frame that brings the deepest
    penetration down to its limit; frames that need more than max_shift_m get None."""
    mesh = trimesh.load(glb, force="mesh")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    R = rot6d_to_R(np.array(result["object"]["rot6d"]))
    t = np.array(result["object"]["transl"])
    V = np.array(result["mano"]["vertices"])
    shifts = {}
    for f, limit in zip(frames, limits):
        shift = np.zeros(3)
        for _ in range(iterations):
            local = ((V[f] + shift - t[f]) @ R[f]).astype(np.float32)
            sd = scene.compute_signed_distance(o3d.core.Tensor(local)).numpy() * 1000
            if -sd.min() <= limit:
                break
            inside = sd < 0
            closest = scene.compute_closest_points(o3d.core.Tensor(local[inside]))["points"].numpy()
            outward = ((closest - local[inside]) * (-sd[inside])[:, None]).sum(0)
            n = R[f] @ (outward / max(np.linalg.norm(outward), 1e-9))
            shift = shift + n * ((-sd.min() - limit) + 0.5) / 1000
        else:
            shift = None
        if shift is not None and np.linalg.norm(shift) > max_shift_m:
            shift = None
        shifts[f] = shift
    return shifts


def interaction(result, glb):
    depth, gap = penetration(result, glb)
    return {"penetration_gt5mm": float(np.mean(depth > 5)), "penetration_median_mm": float(np.median(depth)),
            "contact_within_5mm": float(np.mean(gap < 5)), "gap_median_mm": float(np.median(gap))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("all", "safe", "shift"), default="all",
                        help="safe: keep the optimized fingers in frames where the HaPTIC fingers "
                             "penetrate more than max(--pen-limit-mm, optimized penetration)")
    parser.add_argument("--pen-limit-mm", type=float, default=5.0)
    parser.add_argument("--max-shift-mm", type=float, default=15.0,
                        help="shift: largest rigid hand translation used to undo a penetration; "
                             "frames needing more keep the optimized fingers")
    args = parser.parse_args()
    case = args.output_dir.resolve()
    results = case / "results"
    results.mkdir(parents=True, exist_ok=True)
    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    report = {}
    for video in VIDEOS:
        source = args.source.resolve() / "results"
        result = json.loads((source / f"{video}.json").read_text())
        shutil.copy2(source / f"{video}.glb", results / f"{video}.glb")
        haptic = np.load(ROOT / f"outputs/haptic/{video}/hand.npz")
        pose = np.array(result["mano"]["pose"])
        before = interaction(result, results / f"{video}.glb")
        finger_change = float(np.abs(pose[:, 3:] - haptic["pose"][:, 3:]).mean())
        pose[:, 3:] = haptic["pose"][:, 3:]
        optimized_pose = np.array(result["mano"]["pose"])
        optimized_depth, _ = penetration(result, results / f"{video}.glb")
        r = lambda a: np.round(np.asarray(a, dtype=np.float64), 5).tolist()

        def forward(p):
            P = torch.as_tensor(p, dtype=torch.float32)
            betas = torch.as_tensor(result["mano"]["betas"], dtype=torch.float32)
            out = mano(global_orient=P[:, :3], hand_pose=P[:, 3:], betas=betas[None].expand(len(P), -1),
                       transl=torch.as_tensor(result["mano"]["transl"], dtype=torch.float32))
            result["mano"]["pose"] = r(p)
            result["mano"]["vertices"] = r(out.vertices.detach().numpy())
            result["mano"]["joints"] = r(out.joints.detach().numpy())

        forward(pose)
        kept = np.zeros(len(pose), bool)
        if args.mode == "safe":
            depth, _ = penetration(result, results / f"{video}.glb")
            kept = depth > np.maximum(args.pen_limit_mm, optimized_depth)
            pose[kept, 3:] = optimized_pose[kept, 3:]
            forward(pose)
        shifted = np.zeros(len(pose), bool)
        if args.mode == "shift":
            depth, _ = penetration(result, results / f"{video}.glb")
            limits = np.maximum(args.pen_limit_mm, optimized_depth)
            frames = np.flatnonzero(depth > limits)
            shifts = push_out(result, results / f"{video}.glb", frames, limits[frames], args.max_shift_mm / 1000)
            transl = np.array(result["mano"]["transl"])
            for f, shift in shifts.items():
                if shift is None:
                    kept[f] = True
                    pose[f, 3:] = optimized_pose[f, 3:]
                else:
                    shifted[f] = True
                    transl[f] += shift
            result["mano"]["transl"] = r(transl)
            forward(pose)
        (results / f"{video}.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        report[video] = {"finger_change_from_haptic_rad": finger_change,
                         "optimized_fingers_kept_fraction": float(kept.mean()),
                         "shifted_fraction": float(shifted.mean()), "before": before,
                         "after": interaction(result, results / f"{video}.glb")}
        print(video, json.dumps(report[video]), flush=True)
    (case / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    package(case)


if __name__ == "__main__":
    main()
