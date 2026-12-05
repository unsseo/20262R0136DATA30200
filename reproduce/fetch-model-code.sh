#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

fetch() {
    local path="submodules/$1" url="$2" revision="$3"
    if [[ -d "$path/.git" ]] || [[ -f "$path/.git" ]]; then
        if [[ "$(git -C "$path" rev-parse HEAD)" != "$revision" ]]; then
            printf 'Existing checkout %s does not match %s\n' "$path" "$revision" >&2
            return 1
        fi
        return
    fi
    git clone --no-checkout "$url" "$path"
    git -C "$path" checkout --detach "$revision"
    git -C "$path" submodule update --init --recursive
}

fetch FoundationPose https://github.com/NVlabs/FoundationPose.git a1b694b83e633c2cb6115b9063d940a687759392
fetch haptic https://github.com/JudyYe/haptic.git f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df
fetch sam-3d-objects https://github.com/facebookresearch/sam-3d-objects.git f91db411c50efee93d8db7aeb323885650f6f722
fetch sam3 https://github.com/facebookresearch/sam3.git 31cb7e624e4fe95301b1be1d4e809111593d2e45
