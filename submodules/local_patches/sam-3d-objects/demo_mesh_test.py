import trimesh
import numpy as np
from pathlib import Path

mesh = output["glb"]

if mesh is None:
    raise RuntimeError("GLB 메시 생성 실패")

print("Original faces:", len(mesh.faces))
print("Original vertices:", len(mesh.vertices))

# 원본 메시 백업
mesh.export("mesh_raw.glb")

# 중심점 보정
mesh.vertices -= mesh.centroid

# 최종 저장 경로
out_dir = Path("../../results")
out_dir.mkdir(exist_ok=True)

mesh.export(out_dir / "easy_02.glb")

print("Saved:", out_dir / "easy_02.glb")