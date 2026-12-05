"""Build the local point picker after extracting the first RGB frame of each video."""
from base64 import b64encode
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
videos = ("easy_01", "easy_02", "normal_01", "normal_02", "hard_01", "hard_02")
frames = {}
for video in videos:
    image = root / "data" / video / "frames" / "000000.jpg"
    frames[video] = b64encode(image.read_bytes()).decode("ascii")
template = (here / "point_picker.template.html").read_text()
output = root / "object_point_picker.html"
output.write_text(template.replace("__FRAME_JSON__", json.dumps(frames)))
print(output)
