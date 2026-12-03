#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

fetch() {
    local directory="submodules/$1" url="$2" revision="$3"
    if [[ -d "$directory/.git" ]]; then
        if [[ "$(git -C "$directory" rev-parse HEAD)" != "$revision" ]]; then
            printf 'Existing checkout has a different revision: %s\n' "$directory" >&2
            return 1
        fi
        return
    fi
    if [[ -e "$directory" ]]; then
        printf 'Move the existing directory before fetching: %s\n' "$directory" >&2
        return 1
    fi
    git -c init.defaultBranch=main init "$directory"
    git -C "$directory" remote add origin "$url"
    git -C "$directory" fetch --depth=1 origin "$revision"
    git -C "$directory" checkout --detach FETCH_HEAD
    git -C "$directory" submodule update --init --recursive
}

fetch sam3 https://github.com/facebookresearch/sam3.git 31cb7e624e4fe95301b1be1d4e809111593d2e45
fetch sam-3d-objects https://github.com/facebookresearch/sam-3d-objects.git f91db411c50efee93d8db7aeb323885650f6f722
fetch haptic https://github.com/JudyYe/haptic.git f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df
fetch FoundationPose https://github.com/NVlabs/FoundationPose.git a1b694b83e633c2cb6115b9063d940a687759392
