"""Print experimental first-frame prompts from cached SAM3 object masks."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def main():
    root = Path(__file__).resolve().parents[2]
    videos = json.loads((root / "reproduce/videos.json").read_text())
    points = {}
    for video in videos:
        path = root / "outputs/sam3_tracking" / video / "mask_000000.png"
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 0
        if not mask.any():
            raise ValueError(f"Empty first-frame mask: {path}")
        # Treat pixels outside the frame as background, including at image edges.
        distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(distance.argmax(), mask.shape)
        points[video] = [[int(x), int(y)]]
    print(json.dumps(points, indent=2))


if __name__ == "__main__":
    main()
