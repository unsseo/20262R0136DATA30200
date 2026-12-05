#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

workspace="$PWD/outputs/uniform_start0_submission"
if [[ ! -d "$workspace" ]]; then
    staging=$(mktemp -d "$PWD/outputs/uniform_submission_prepare.XXXXXX")
    mkdir "$staging/main" "$staging/tools" "$staging/reproduce"
    python3 - "$staging" <<'PY'
from pathlib import Path
from shutil import copy2
import sys
from zipfile import ZipFile

dest = Path(sys.argv[1])
with ZipFile("main.zip") as archive:
    for name in archive.namelist():
        if not name.endswith("/"):
            copy2(name, dest / name)
for name in ("check_results.py", "render_views.py", "mesh_view.py", "overlay.py"):
    copy2(Path("tools") / name, dest / "tools" / name)
for name in ("run_manual_submission.sh", "videos.json"):
    copy2(Path("reproduce") / name, dest / "reproduce" / name)
for name in ("data", "submodules", "mano_models", ".venv-sam3", ".venv-sam3d",
             ".venv-moge", ".venv-haptic", ".venv-fpose"):
    (dest / name).symlink_to(Path(name).resolve(), target_is_directory=True)
PY
    mv -T -- "$staging" "$workspace"
fi

printf 'Uniform run directory: %s\n' "$workspace"
if [[ "${1:-}" == "--prepare-only" ]]; then
    exit 0
fi
cd "$workspace"
bash reproduce/run_manual_submission.sh
python3 - <<'PY'
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

temp = Path("main.pending.zip")
with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(Path("main").iterdir()):
        if path.is_file():
            archive.write(path, path.as_posix())
with ZipFile(temp) as archive:
    if archive.testzip() is not None:
        raise SystemExit("Code ZIP failed integrity verification")
temp.replace("main.zip")
PY
