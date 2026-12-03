
from pathlib import Path
import subprocess

# 프로젝트 최상위 폴더
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# README에 명시된 영상별 프레임 수
EXPECTED_FRAMES = {
    "easy_01": 131,
    "easy_02": 451,
    "normal_01": 321,
    "normal_02": 331,
    "hard_01": 601,
    "hard_02": 481,
}


def extract_frames(video_id, expected_count):
    video_path = DATA_DIR / f"{video_id}.mp4"
    frames_dir = DATA_DIR / video_id / "frames"

    if not video_path.is_file():
        raise FileNotFoundError(
            f"영상 파일이 없습니다: {video_path}"
        )

    frames_dir.mkdir(parents=True, exist_ok=True)

    # 이전 실행에서 생성된 프레임 정리
    for frame_path in frames_dir.glob("*.jpg"):
        frame_path.unlink()

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vsync", "0",
        "-start_number", "0",
        "-q:v", "2",
        str(frames_dir / "%06d.jpg"),
    ]

    print(f"[START] {video_id}")

    subprocess.run(command, check=True)

    frames = sorted(frames_dir.glob("*.jpg"))
    actual_count = len(frames)

    # 프레임 개수 및 번호 검증
    expected_names = [
        f"{i:06d}.jpg"
        for i in range(expected_count)
    ]
    actual_names = [p.name for p in frames]

    if actual_names != expected_names:
        raise RuntimeError(
            f"{video_id}: 프레임 검증 실패 "
            f"(예상 {expected_count}, 실제 {actual_count})"
        )

    print(f"[OK] {video_id}: {actual_count} frames")


def main():
    for video_id, expected_count in EXPECTED_FRAMES.items():
        extract_frames(video_id, expected_count)

    print("\n모든 영상의 프레임 추출 및 검증 완료!")


if __name__ == "__main__":
    main()
