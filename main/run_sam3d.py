"""
STEP: SAM 3D Objects mesh from one RGB frame + SAM3 object mask (mesh only).

Runs the unmodified facebookresearch/sam-3d-objects code with two runtime patches, so the
submission does not depend on local edits inside submodules/:
  1. GPU memory (24 GB A10G): before decoding the structured latent, the generators,
     encoders and condition embedders are moved to the CPU.
  2. Mesh-only decoding: the Gaussian decoder is skipped; to_glb() accepts a missing
     Gaussian (vertex colors are used instead of baked textures).

Output: outputs/sam3d/<video>/mesh_<frame>_raw.glb (normalized object space)
Run with .venv-sam3d (several videos share one model load):
  .venv-sam3d/bin/python main/run_sam3d.py --video easy_02 --frame 170
  .venv-sam3d/bin/python main/run_sam3d.py --items easy_01:120 normal_01:40
"""

import argparse
import gc
import os
import sys
import types
from pathlib import Path

# kaolin (imported by SAM 3D) compiles functions with torch.jit.script at import time, which
# segfaults with torch 2.5.1 / Python 3.11 here; with TorchScript off they run eagerly.
os.environ.setdefault("PYTORCH_JIT", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

OFFLOAD = ["ss_generator", "slat_generator", "ss_encoder", "ss_decoder", "slat_decoder_gs",
           "slat_decoder_gs_4"]


def patch_pipeline(pipe):
    decode_orig, post_orig = pipe.decode_slat, pipe.postprocess_slat_output

    def decode_slat(self, slat, formats):
        for name in OFFLOAD:
            if name in self.models and self.models[name] is not None:
                self.models[name].cpu()
        for emb in self.condition_embedders.values():
            if isinstance(emb, torch.nn.Module):
                emb.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        return decode_orig(slat, formats)

    def postprocess_slat_output(self, outputs, *args, **kwargs):
        added = "gaussian" not in outputs
        if added:
            outputs["gaussian"] = [None]
        res = post_orig(outputs, *args, **kwargs)
        if added:
            res.pop("gaussian", None)
        return res

    pipe.decode_slat = types.MethodType(decode_slat, pipe)
    pipe.postprocess_slat_output = types.MethodType(postprocess_slat_output, pipe)
    pipe.decode_formats = ["mesh"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video")
    p.add_argument("--frame", type=int)
    p.add_argument("--items", nargs="*", default=[], help="video:frame pairs")
    p.add_argument("--mask-source", default="sam3_tracking")
    p.add_argument("--mask-dir", default=None, help="override: folder with mask_<frame>.png")
    p.add_argument("--sam3d-root", default=str(ROOT / "submodules" / "sam-3d-objects"))
    p.add_argument("--out", default=None)
    a = p.parse_args()

    items = [(v, int(f)) for v, f in (it.split(":") for it in a.items)]
    if a.video is not None:
        items.append((a.video, a.frame))
    if not items:
        raise SystemExit("give --video/--frame or --items")
    if a.out and len(items) > 1:
        raise SystemExit("--out works with a single item only")

    # notebook/inference.py sets CUDA_HOME from CONDA_PREFIX (it assumes a conda env);
    # in a venv, point it at the CUDA toolkit that matches the torch build (cu121).
    os.environ.setdefault("CONDA_PREFIX", os.environ.get("CUDA_HOME", "/usr/local/cuda-12.1"))
    sam3d = Path(a.sam3d_root)
    os.chdir(sam3d)  # the pipeline config uses paths relative to the repo root
    sys.path.insert(0, str(sam3d / "notebook"))
    from inference import Inference

    inference = Inference("checkpoints/hf/pipeline.yaml", compile=False)
    patch_pipeline(inference._pipeline)
    pipe = inference._pipeline

    for video, frame in items:
        tag = f"{frame:06d}"
        image = np.array(Image.open(ROOT / "data" / video / "frames" / f"{tag}.jpg").convert("RGB"))
        mdir = Path(a.mask_dir) if a.mask_dir else ROOT / "outputs" / a.mask_source / video
        mask = np.array(Image.open(mdir / f"mask_{tag}.png").convert("L")) > 0
        if not mask.any():
            raise ValueError(f"{video}: empty object mask at frame {frame}")
        # models were offloaded to the CPU before the previous decode: bring them back
        for m in pipe.models.values():
            if isinstance(m, torch.nn.Module):
                m.to(pipe.device)
        for emb in pipe.condition_embedders.values():
            if isinstance(emb, torch.nn.Module):
                emb.to(pipe.device)
        output = inference(image, mask.astype(np.uint8), seed=42)
        mesh = output.get("glb")
        if mesh is None:
            raise RuntimeError(f"{video}: SAM 3D returned no mesh")
        out = Path(a.out) if a.out else ROOT / "outputs" / "sam3d" / video / f"mesh_{tag}_raw.glb"
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out))
        print(f"Saved {out}  vertices {len(mesh.vertices)}  faces {len(mesh.faces)}", flush=True)
        del output
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
