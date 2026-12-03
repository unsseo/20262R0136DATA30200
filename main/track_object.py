
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_video_predictor


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "submodules/sam3/checkpoints/sam3.pt"


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def extract_mask(outputs, height, width, target_id=None):
    """
    Extract a binary mask from SAM3 video outputs.
    Supports common SAM3 output formats.
    """
    if not isinstance(outputs, dict):
        raise RuntimeError(
            f"Unexpected outputs type: {type(outputs)}"
        )

    mask_key = next(
        (
            k for k in (
                "out_binary_masks",
                "out_masks",
                "masks",
                "mask_logits",
            )
            if k in outputs
        ),
        None,
    )

    if mask_key is None:
        raise RuntimeError(
            "No mask key found. Available keys: "
            + str(list(outputs.keys()))
        )

    masks = to_numpy(outputs[mask_key])

    if masks.size == 0:
        return np.zeros((height, width), dtype=np.uint8)

    # Common shapes: [N, 1, H, W], [N, H, W], [H, W]
    while masks.ndim > 3 and masks.shape[1] == 1:
        masks = np.squeeze(masks, axis=1)

    if masks.ndim == 2:
        masks = masks[None, ...]

    if masks.ndim != 3:
        raise RuntimeError(
            f"Unexpected mask shape: {masks.shape}"
        )

    obj_ids = outputs.get("out_obj_ids")
    selected_idx = 0

    if obj_ids is not None:
        ids = to_numpy(obj_ids).reshape(-1).tolist()

        if target_id is not None:
            if target_id not in ids:
                return np.zeros(
                    (height, width), dtype=np.uint8
                )
            selected_idx = ids.index(target_id)

    if selected_idx >= len(masks):
        return np.zeros((height, width), dtype=np.uint8)

    mask = masks[selected_idx]

    # Binary masks are already boolean.
    # Float masks may represent logits or probabilities.
    if mask.dtype == np.bool_:
        binary = mask
    elif np.issubdtype(mask.dtype, np.floating):
        if mask.min() < 0 or mask.max() > 1:
            binary = mask > 0
        else:
            binary = mask > 0.5
    else:
        binary = mask > 0

    binary = binary.astype(np.uint8) * 255

    if binary.shape != (height, width):
        binary = np.asarray(
            Image.fromarray(binary).resize(
                (width, height),
                Image.Resampling.NEAREST,
            )
        )

    return binary


def save_results(frame_path, mask, output_dir):
    with Image.open(frame_path) as img:
        rgb = np.asarray(img.convert("RGB"))

    mask_path = output_dir / f"mask_{frame_path.stem}.png"
    overlay_path = output_dir / f"overlay_{frame_path.stem}.png"

    Image.fromarray(mask).save(mask_path)

    overlay = rgb.copy()
    selected = mask > 0

    if selected.any():
        overlay[selected] = (
            0.5 * rgb[selected].astype(np.float32)
            + 0.5 * np.array(
                [255, 0, 0], dtype=np.float32
            )
        ).astype(np.uint8)

    Image.fromarray(overlay).save(overlay_path)


def track_video(video_id, prompt, max_frames=None):
    frame_dir = ROOT / "data" / video_id / "frames"
    output_dir = ROOT / "outputs/sam3_tracking" / video_id

    if not frame_dir.is_dir():
        raise FileNotFoundError(frame_dir)

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")

    frames = sorted(frame_dir.glob("*.jpg"))

    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("--max-frames must be positive")
        frames = frames[:max_frames]

    if not frames:
        raise RuntimeError("No JPG frames found")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Video: {video_id}", flush=True)
    print(f"Prompt: {prompt}", flush=True)
    print(f"Frames: {len(frames)}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Video Predictor: use the existing local checkpoint.
    predictor = build_sam3_video_predictor(
        checkpoint_path=str(CHECKPOINT),
        gpus_toㅊ_use=[0],
    )

    session_id = None

    try:
        # A frame directory can be used as a video resource.
        # For short test runs, use a separate directory
        # containing only the desired frames.
        session = predictor.start_session(
            resource_path=str(frame_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )
        session_id = session["session_id"]

        response = predictor.add_prompt(
            session_id=session_id,
            frame_idx=0,
            text=prompt,
        )

        print(
            "Initial output keys:",
            list(response["outputs"].keys()),
            flush=True,
        )

        initial_ids = response["outputs"].get("out_obj_ids")
        target_id = None

        if initial_ids is not None:
            ids = to_numpy(initial_ids).reshape(-1).tolist()
            print("Detected object IDs:", ids, flush=True)

            if len(ids) == 1:
                target_id = ids[0]
            elif len(ids) > 1:
                print(
                    "WARNING: Multiple objects detected. "
                    "Using the first object; visually verify it.",
                    flush=True,
                )
                target_id = ids[0]

        with Image.open(frames[0]) as img:
            width, height = img.size

        # Save initial frame.
        initial_mask = extract_mask(
            response["outputs"],
            height,
            width,
            target_id,
        )
        save_results(frames[0], initial_mask, output_dir)

        # Propagate only forward to avoid duplicate outputs.
        with torch.inference_mode():
            for result in predictor.propagate_in_video(
                session_id=session_id,
                propagation_direction="forward",
                start_frame_idx=0,
                max_frame_num_to_track=len(frames),
            ):
                idx = int(result["frame_index"])

                if idx < 0 or idx >= len(frames):
                    continue

                mask = extract_mask(
                    result["outputs"],
                    height,
                    width,
                    target_id,
                )

                save_results(frames[idx], mask, output_dir)

                print(
                    f"[{idx + 1}/{len(frames)}] "
                    f"{frames[idx].name} "
                    f"mask_pixels={(mask > 0).sum()}",
                    flush=True,
                )

    finally:
        if session_id is not None:
            predictor.close_session(session_id)

        predictor.shutdown()

    print(f"Completed: {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    track_video(
        args.video,
        args.prompt,
        args.max_frames,
    )


if __name__ == "__main__":
    main()
