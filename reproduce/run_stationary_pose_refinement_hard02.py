"""Refit one hard_02 object pose across its stationary frames on CPU."""

import argparse
import json
from pathlib import Path

import cv2

from run_leaderboard_ablations import SELECTED, VIDEOS, check_results, copy_results
from run_stationary_object_comparison import process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    case = parser.parse_args().output_dir.resolve()
    case.mkdir(parents=True)
    video = "hard_02"
    cv2.setNumThreads(2)
    copy_results(SELECTED, case, (video,))
    summary = process(video, VIDEOS[video]["frames"], case, refine=True)
    (case / "stationary_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)
    check_results(case, (video,))


if __name__ == "__main__":
    main()
