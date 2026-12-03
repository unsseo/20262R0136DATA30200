"""Verify the backed-up intermediates and restore them to outputs/."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "reproduce"
VIDEOS = json.loads((HERE / "videos.json").read_text())


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", metavar="VIDEO")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for video in args.videos or VIDEOS:
        if video not in VIDEOS:
            parser.error(f"unknown video: {video}")
        archive = HERE / "cache" / f"{video}.zip"
        if sha256(archive) != VIDEOS[video]["cache_sha256"]:
            raise ValueError(f"SHA-256 mismatch: {archive}")
        with ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError(f"Invalid ZIP member: {archive}")
            members = bundle.namelist()
            for member in members:
                path = Path(member)
                target = (ROOT / path).resolve()
                if (path.parts[:1] != ("outputs",) or ".." in path.parts
                        or not target.is_relative_to(ROOT / "outputs")):
                    raise ValueError(f"Unsafe ZIP member: {member}")
            if not args.verify_only:
                for member in members:
                    target = ROOT / member
                    data = bundle.read(member)
                    if target.exists() and target.read_bytes() != data:
                        raise FileExistsError(f"Move the conflicting file before restoring: {target}")
                bundle.extractall(ROOT)
        print(f"{video}: {'verified' if args.verify_only else 'restored'} ({len(members)} files)")


if __name__ == "__main__":
    main()
