#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || -z "$2" || "$2" == -* ]]; then
    printf 'Usage: %s {preview|copy|verify} SSH_TARGET [DESTINATION]\n' "$0" >&2
    exit 2
fi

mode=$1
aws_target=$2
destination=${3:-/home/ubuntu}
if [[ ! -d "$destination" || ! -w "$destination" ]]; then
    printf 'Destination must be an existing writable directory: %s\n' "$destination" >&2
    exit 2
fi

options=(-aHr --sparse --relative --protect-args --files-from=-)
case "$mode" in
    preview) options+=(--dry-run --stats) ;;
    copy) options+=(--partial --info=progress2 --stats) ;;
    verify) options+=(--dry-run --checksum --itemize-changes --out-format='%i %n%L') ;;
    *) printf 'Expected preview, copy or verify.\n' >&2; exit 2 ;;
esac

exec rsync "${options[@]}" -- "$aws_target:/home/ubuntu/" "${destination%/}/" <<'PATHS'
DATA302_Final_Project/
DATA302_legacy_text.CF1OYR/
DATA302_pre_penalty.y5y8kq7b/
DATA302_GPU_handoff/check-gpu-project.sh
.cache/huggingface/hub/
.cache/torch/hub/
PATHS
