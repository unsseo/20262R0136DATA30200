"""Progress video per video: what exists so far, side by side.

  panel 1: input + SAM3 masks (object red, hand cyan)
  panel 2: HaPTIC hand mesh + 21-joint skeleton (outputs/haptic/<v>/hand.npz)
  panel 3/4 (if results/<v>.json exists): front and side renders (outputs/render/<v>_*.mp4)

.venv-fpose/bin/python tools/progress_video.py easy_01 easy_02 ...
-> outputs/progress/<video>.mp4
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from overlay import project  # noqa: E402
from vis_hand import draw_mesh, draw_skeleton, joints21  # noqa: E402

TILE = (480, 360)


def label(img, text):
    ImageDraw.Draw(img).text((6, 4), text, fill=(255, 255, 0))
    return img


def make(video):
    frames = sorted((ROOT / "data" / video / "frames").glob("*.jpg"))
    hp = ROOT / "outputs" / "haptic" / video / "hand.npz"
    hand = np.load(hp) if hp.exists() else None
    extra = []
    for k in ["front", "side"]:
        p = ROOT / "outputs" / "render" / f"{video}_{k}.mp4"
        if p.exists() and (ROOT / "results" / f"{video}.json").exists():
            extra.append((k, imageio.get_reader(p)))
    J = joints21(hand["vertices"], hand["joints"]) if hand is not None else None
    out = ROOT / "outputs" / "progress"
    out.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(out / f"{video}.mp4", fps=30, quality=7, macro_block_size=8)
    for t, fp in enumerate(frames):
        img = Image.open(fp).convert("RGB")
        a = np.array(img)
        for sub, col in [("sam3_tracking", (255, 40, 40)), ("sam3_hand", (40, 200, 255))]:
            mp = ROOT / "outputs" / sub / video / f"mask_{fp.stem}.png"
            if mp.exists():
                m = np.array(Image.open(mp)) > 0
                a[m] = (0.45 * a[m] + 0.55 * np.array(col)).astype(np.uint8)
        tiles = [label(Image.fromarray(a).resize(TILE), f"{video} t={t}  SAM3 masks (object red, hand cyan)")]
        if hand is not None:
            ov = draw_mesh(img.copy(), hand["vertices"][t], hand["faces"], hand["K"])
            uv, _ = project(J[t], hand["K"])
            tiles.append(label(draw_skeleton(ov, uv).resize(TILE), "HaPTIC hand (MANO mesh + joints)"))
        for k, rd in extra:
            tiles.append(label(Image.fromarray(rd.get_data(t)).resize(TILE),
                               "final result: front" if k == "front" else "final result: side (fixed view)"))
        cols = 2
        rows = (len(tiles) + 1) // 2
        sheet = Image.new("RGB", (cols * TILE[0], rows * TILE[1]))
        for i, tl in enumerate(tiles):
            sheet.paste(tl, (i % cols * TILE[0], i // cols * TILE[1]))
        w.append_data(np.asarray(sheet))
    w.close()
    return str(out / f"{video}.mp4")


if __name__ == "__main__":
    vids = sys.argv[1:]
    with ProcessPoolExecutor(min(6, len(vids))) as ex:
        for p in ex.map(make, vids):
            print("wrote", p, flush=True)
