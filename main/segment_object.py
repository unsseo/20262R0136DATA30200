
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# ==================================================
# Project paths
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    ROOT
    / "submodules"
    / "sam3"
    / "checkpoints"
    / "sam3.pt"
)


def segment_video(
    video_id: str,
    prompt: str,
    threshold: float = 0.5,
    max_frames: int | None = None,
):
    """
    Segment an object from RGB video frames using SAM3.

    Parameters
    ----------
    video_id : str
        Video directory name, e.g. easy_01.

    prompt : str
        Text prompt describing the target object.

    threshold : float
        SAM3 detection confidence threshold.

    max_frames : int or None
        Number of frames to process.
        None means process all frames.
    """

    # ==================================================
    # 1. Paths
    # ==================================================

    frame_dir = ROOT / "data" / video_id / "frames"

    output_dir = ROOT / "outputs" / "sam3" / video_id

    # ==================================================
    # 2. Validate inputs
    # ==================================================

    if not frame_dir.is_dir():
        raise FileNotFoundError(
            f"Frame directory not found: {frame_dir}"
        )

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"SAM3 checkpoint not found: {CHECKPOINT}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available."
        )

    frames = sorted(frame_dir.glob("*.jpg"))

    if max_frames is not None:
        if max_frames < 1:
            raise ValueError(
                "--max-frames must be greater than 0."
            )

        frames = frames[:max_frames]

    if not frames:
        raise RuntimeError(
            f"No JPG frames found in {frame_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==================================================
    # 3. Print configuration
    # ==================================================

    print("=" * 55)
    print("SAM3 Object Segmentation")
    print(f"Video ID       : {video_id}")
    print(f"Text prompt    : {prompt}")
    print(f"Frames         : {len(frames)}")
    print(f"GPU            : {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint     : {CHECKPOINT}")
    print(f"Output         : {output_dir}")
    print("=" * 55, flush=True)

    # ==================================================
    # 4. Load SAM3 model
    # ==================================================

    print("Loading SAM3 model...", flush=True)

    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT),
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        compile=False,
    )

    # Keep model weights in FP32.
    # Do NOT force model.to(torch.bfloat16).
    model.eval()

    processor = Sam3Processor(
        model,
        confidence_threshold=threshold,
    )

    print(
        "SAM3 model loaded successfully.",
        flush=True,
    )

    # ==================================================
    # 5. Process frames
    # ==================================================

    for idx, frame_path in enumerate(frames):

        print(
            f"[{idx + 1}/{len(frames)}] "
            f"Processing {frame_path.name}",
            flush=True,
        )

        with Image.open(frame_path) as img:
            image = img.convert("RGB")

        # --------------------------------------------------
        # SAM3 inference
        #
        # Model weights: FP32
        # CUDA autocast: BF16
        # --------------------------------------------------

        with torch.inference_mode():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=True,
            ):
                state = processor.set_image(image)

                state = processor.set_text_prompt(
                    state=state,
                    prompt=prompt,
                )

        # ==================================================
        # 6. Read segmentation outputs
        # ==================================================

        masks = state.get("masks")
        scores = state.get("scores")

        if masks is None or len(masks) == 0:

            print(
                "  No object detected.",
                flush=True,
            )

            mask = np.zeros(
                (image.height, image.width),
                dtype=np.uint8,
            )

        else:

            # Select highest-confidence detection.
            if scores is not None and len(scores) > 0:

                best_idx = int(
                    torch.as_tensor(scores)
                    .argmax()
                    .item()
                )

            else:
                best_idx = 0

            mask_tensor = torch.as_tensor(
                masks[best_idx]
            )

            mask_array = (
                mask_tensor
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            mask_array = np.squeeze(mask_array)

            if mask_array.ndim != 2:
                raise RuntimeError(
                    "Unexpected mask shape: "
                    f"{mask_array.shape}"
                )

            mask = (
                (mask_array > 0.5)
                .astype(np.uint8)
                * 255
            )

        # ==================================================
        # 7. Validate mask dimensions
        # ==================================================

        expected_shape = (
            image.height,
            image.width,
        )

        if mask.shape != expected_shape:
            raise RuntimeError(
                f"Mask shape {mask.shape} does not match "
                f"image shape {expected_shape}"
            )

        # ==================================================
        # 8. Save binary mask
        # ==================================================

        mask_path = (
            output_dir
            / f"mask_{frame_path.stem}.png"
        )

        Image.fromarray(mask).save(
            mask_path
        )

        # ==================================================
        # 9. Save visualization overlay
        # ==================================================

        rgb = np.asarray(image)

        overlay = rgb.copy()

        selected = mask > 0

        if selected.any():

            overlay[selected] = (
                0.5 * rgb[selected].astype(np.float32)
                + 0.5 * np.array(
                    [255, 0, 0],
                    dtype=np.float32,
                )
            ).astype(np.uint8)

        overlay_path = (
            output_dir
            / f"overlay_{frame_path.stem}.png"
        )

        Image.fromarray(overlay).save(
            overlay_path
        )

        print(
            f"  Saved: {mask_path.name}, "
            f"{overlay_path.name}",
            flush=True,
        )

    # ==================================================
    # 10. Finish
    # ==================================================

    print("=" * 55)
    print("SAM3 segmentation completed.")
    print(f"Output directory: {output_dir}")
    print("=" * 55)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Extract object masks from video "
            "frames using SAM3."
        )
    )

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Video ID, e.g. easy_01",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text description of target object",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="SAM3 confidence threshold",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            "Maximum number of frames to process. "
            "Default: all frames."
        ),
    )

    args = parser.parse_args()

    segment_video(
        video_id=args.video,
        prompt=args.prompt,
        threshold=args.threshold,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
