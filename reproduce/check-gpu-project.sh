#!/usr/bin/env bash
set -uo pipefail

cd /home/ubuntu/DATA302_Final_Project || exit
failed=0
for command in nvidia-smi nvcc ffmpeg; do
    if ! command -v "$command" >/dev/null; then
        printf 'Missing command: %s\n' "$command" >&2
        failed=1
    fi
done
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || failed=1
fi

for stage in sam3 sam3d moge haptic fpose; do
    printf '\n%s\n' "$stage"
    ".venv-$stage/bin/python" - <<'PY' || failed=1
import sys
import torch

print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, CUDA build {torch.version.cuda}")
torch.zeros(1, device="cuda").add_(1)
torch.cuda.synchronize()
print(torch.cuda.get_device_name(0))
PY
done

for file in mano_models/MANO_RIGHT.pkl data/{easy_01,easy_02,normal_01,normal_02,hard_01,hard_02}.mp4; do
    if [[ ! -s "$file" ]]; then
        printf 'Missing input: %s\n' "$file" >&2
        failed=1
    fi
done
exit "$failed"
