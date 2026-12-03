"""
STEP 1: Refine the raw SAM 3D Objects mesh.

  raw GLB  ->  keep outer shell  ->  quadric decimation  ->  repair  ->  center  ->  GLB

* SAM 3D's marching-cubes output contains the outer surface plus inward-facing
  inner shells (negative volume, i.e. cavities). They are not part of the object
  surface, so only the largest outward-facing (positive-volume) component is kept.
* The mesh is decimated to at most --max-faces faces (README §5.2: <= 10,000).
* The output stays in SAM 3D's normalized object units unless --scale is given.
  The metric scale must come from a measurement (SAM 3D layout scale / MoGe
  depth), not from a hand-tuned value, so it is applied in a later step.

Run with .venv-sam3d (open3d + trimesh):
  .venv-sam3d/bin/python main/refine_mesh.py --video easy_02 --frame 170
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parents[1]


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise RuntimeError(f"No triangle mesh in {path}")
    return mesh


def describe(mesh):
    parts = mesh.split(only_watertight=False)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "components": int(len(parts)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "extents": np.round(mesh.extents, 5).tolist(),
        "bbox_diagonal": round(float(np.linalg.norm(mesh.extents)), 5),
        "centroid": np.round(mesh.centroid, 6).tolist(),
        "volume": round(float(mesh.volume), 6) if mesh.is_watertight else None,
    }


def keep_outer_shell(mesh):
    """Largest component by area among outward-facing (positive-volume) shells."""
    parts = mesh.split(only_watertight=False)
    outward = [p for p in parts if not p.is_watertight or p.volume > 0]
    if not outward:
        outward = parts
    return max(outward, key=lambda p: p.area)


def decimate(mesh, max_faces):
    if len(mesh.faces) <= max_faces:
        return mesh.copy()

    o3 = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    colors = getattr(mesh.visual, "vertex_colors", None)
    if colors is not None and len(colors) == len(mesh.vertices):
        o3.vertex_colors = o3d.utility.Vector3dVector(
            np.asarray(colors)[:, :3].astype(np.float64) / 255.0
        )

    o3 = o3.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
    o3.remove_duplicated_vertices()
    o3.remove_degenerate_triangles()
    o3.remove_duplicated_triangles()
    o3.remove_non_manifold_edges()
    o3.remove_unreferenced_vertices()

    out = trimesh.Trimesh(
        vertices=np.asarray(o3.vertices),
        faces=np.asarray(o3.triangles),
        process=True,
    )
    if o3.has_vertex_colors():
        rgb = (np.clip(np.asarray(o3.vertex_colors), 0, 1) * 255).astype(np.uint8)
        out.visual.vertex_colors = np.hstack([rgb, np.full((len(rgb), 1), 255, np.uint8)])
    return out


def repair(mesh):
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    # Decimation can leave tiny islands; keep the main one again.
    mesh = max(mesh.split(only_watertight=False), key=lambda p: p.area)
    trimesh.repair.fix_normals(mesh)  # consistent outward winding
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    return mesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="easy_02")
    parser.add_argument("--frame", type=int, default=170)
    parser.add_argument("--max-faces", type=int, default=8000)
    parser.add_argument(
        "--scale", type=float, default=None,
        help="metric scale factor (normalized units -> meters); "
             "leave unset until it is measured (STEP 2)",
    )
    args = parser.parse_args()

    tag = f"{args.frame:06d}"
    mesh_dir = ROOT / "outputs" / "sam3d" / args.video
    raw_path = mesh_dir / f"mesh_{tag}_raw.glb"
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    raw = load_mesh(raw_path)
    shell = keep_outer_shell(raw)
    refined = repair(decimate(shell, args.max_faces))

    if args.scale is not None:
        refined.apply_scale(args.scale)

    # README §5.2.1: area-weighted surface centroid at the origin.
    center = refined.centroid.copy()
    refined.apply_translation(-center)

    suffix = "metric" if args.scale is not None else "norm"
    out_path = mesh_dir / f"mesh_{tag}_refined_{suffix}.glb"
    refined.export(out_path)

    reloaded = load_mesh(out_path)
    report = {
        "raw": describe(raw),
        "outer_shell": describe(shell),
        "refined": describe(reloaded),
        "removed_centroid_offset": np.round(center, 6).tolist(),
        "scale": args.scale,
        "unit": "meter" if args.scale is not None else "normalized (SAM 3D object space)",
        "checks": {
            "faces_le_10000": len(reloaded.faces) <= 10000,
            "vertices_le_30000": len(reloaded.vertices) <= 30000,
            "centroid_within_1mm": bool(np.abs(reloaded.centroid).max() < 1e-3),
            "single_component": len(reloaded.split(only_watertight=False)) == 1,
            "watertight": bool(reloaded.is_watertight),
        },
    }
    (mesh_dir / f"mesh_{tag}_refined_{suffix}.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
