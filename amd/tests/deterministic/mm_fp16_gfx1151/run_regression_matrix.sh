#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../../.." && pwd)

run_case() {
    local name=$1
    shift

    printf '\n== %s ==\n' "$name"
    (
        cd "$repo_root"
        "$@"
    )
}

run_case \
    default-zero \
    go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35

run_case \
    default-checker \
    go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker

run_case \
    default-checker-bias \
    go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker -bias

run_case \
    default-multi-workgroup \
    go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker -m 32 -n 64 -k 32

run_case \
    nondefault-wide-n64 \
    go run ./amd/tests/deterministic/mm_fp16_gfx1151 \
        -arch rdna35 \
        -kernel-config 1,2,2,1,2,false,false \
        -m 16 \
        -n 64 \
        -k 32 \
        -input-pattern checker

run_case \
    nondefault-unroll4-k64 \
    go run ./amd/tests/deterministic/mm_fp16_gfx1151 \
        -arch rdna35 \
        -kernel-config 1,1,4,1,2,false,false \
        -m 16 \
        -n 32 \
        -k 64 \
        -input-pattern checker
