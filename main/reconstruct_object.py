
import os
import sys
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAM3D = ROOT / "submodules" / "sam-3d-objects"

os.chdir(SAM3D)
sys.path.insert(0, str(SAM3D / "notebook"))

from inference import Inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="easy_02")
    parser.add_argument("--frame", type=int, default=170)
    parser.add_argument(
        "--mask-source",
        choices=["sam3", "sam3_tracking"],
        default="sam3",
    )
    args = parser.parse_args()

    frame_id = f"{args.frame:06d}"

    image_path = ROOT / "data" / args.video / "frames" / f"{frame_id}.jpg"
    mask_path = (
        ROOT / "outputs" / args.mask_source
        / args.video / f"mask_{frame_id}.png"
    )

    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))

    if image.shape[:2] != mask.shape:
        raise ValueError("RGB와 마스크 크기가 다릅니다.")

    mask = (mask > 0).astype(np.uint8)

    if not mask.any():
        raise ValueError("물체 마스크가 비어 있습니다.")

    print("Image:", image_path, flush=True)
    print("Mask:", mask_path, flush=True)
    print("Mask coverage:", round(float(mask.mean()) * 100, 2), "%", flush=True)

    inference = Inference("checkpoints/hf/pipeline.yaml", compile=False)
    inference._pipeline.decode_formats = ["mesh"]

    output = inference(image, mask, seed=42)

    mesh = output.get("glb")
    if mesh is None:
        raise RuntimeError("GLB 생성 실패: Mesh-only 후처리 수정 확인 필요")

    out_dir = ROOT / "outputs" / "sam3d" / args.video
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"mesh_{frame_id}_raw.glb"
    mesh.export(str(out_path))

    print("Saved raw mesh:", out_path, flush=True)
    print("Vertices:", len(mesh.vertices), flush=True)
    print("Faces:", len(mesh.faces), flush=True)


if __name__ == "__main__":
    main()
