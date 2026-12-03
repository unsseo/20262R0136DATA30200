
from pathlib import Path
import inspect
import numpy as np

# ============================================================
# 1. Chumpy 0.70 호환성 처리
# ============================================================

# Python 3.10에서 제거된 inspect.getargspec 복원
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

# NumPy 2.x에서 제거된 타입 별칭 복원
_numpy_aliases = {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "unicode": str,
    "str": str,
}

for name, value in _numpy_aliases.items():
    if name not in np.__dict__:
        setattr(np, name, value)

import torch
import smplx


# ============================================================
# 2. 프로젝트 경로 설정
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
MANO_DIR = ROOT / "mano_models"
MANO_FILE = MANO_DIR / "MANO_RIGHT.pkl"


# ============================================================
# 3. MANO 모델 테스트
# ============================================================

def main():
    print("=== MANO 모델 테스트 ===")

    # 1) MANO 파일 존재 여부 확인
    if not MANO_FILE.is_file():
        raise FileNotFoundError(
            f"MANO 모델 파일이 없습니다: {MANO_FILE}"
        )

    print("[OK] MANO_RIGHT.pkl 파일 확인")

    # 2) MANO 모델 로드
    mano = smplx.MANO(
        model_path=str(MANO_DIR),
        is_rhand=True,
        use_pca=False,
        flat_hand_mean=True,
    )

    print("[OK] MANO 모델 로드 성공")

    # 3) 테스트용 입력 데이터 생성
    # 손 1프레임, 관절 회전 48개
    pose = torch.zeros(
        (1, 48),
        dtype=torch.float32
    )

    # 손 형태 파라미터 10개
    betas = torch.zeros(
        (1, 10),
        dtype=torch.float32
    )

    # 손의 3D 이동 좌표
    transl = torch.zeros(
        (1, 3),
        dtype=torch.float32
    )

    # 4) MANO Forward Pass
    with torch.no_grad():
        output = mano(
            global_orient=pose[:, :3],
            hand_pose=pose[:, 3:],
            betas=betas,
            transl=transl,
        )

    vertices = output.vertices
    joints = output.joints

    # 5) 출력 형태 확인
    print(f"Pose shape: {tuple(pose.shape)}")
    print(f"Vertices shape: {tuple(vertices.shape)}")
    print(f"Joints shape: {tuple(joints.shape)}")

    # 6) 교수님 README 규격 검증
    assert pose.shape == (1, 48), (
        "Pose shape 오류"
    )

    assert vertices.shape == (1, 778, 3), (
        "Vertices shape 오류"
    )

    assert joints.shape == (1, 16, 3), (
        "Joints shape 오류"
    )

    # 7) NaN / Infinity 검증
    assert torch.isfinite(vertices).all(), (
        "Vertices에 NaN 또는 Infinity 존재"
    )

    assert torch.isfinite(joints).all(), (
        "Joints에 NaN 또는 Infinity 존재"
    )

    print("[OK] MANO 출력 규격 검증 성공")
    print("=== 모든 테스트 통과 ===")


if __name__ == "__main__":
    main()
