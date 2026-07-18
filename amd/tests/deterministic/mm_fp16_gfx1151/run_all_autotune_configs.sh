#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../../.." && pwd)
config_file="${script_dir}/../gfx1151/autotune_configs.txt"
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

binary="$tmp_dir/mm_fp16_gfx1151"

(
    cd "$repo_root"
    go build -o "$binary" ./amd/tests/deterministic/mm_fp16_gfx1151
)

configs=()
while IFS= read -r config; do
    if [[ -z "$config" || "$config" == \#* ]]; then
        continue
    fi

    configs+=("$config")
done < "$config_file"

if [[ ${#configs[@]} -eq 0 ]]; then
    printf 'no autotune configs loaded from %s\n' "$config_file" >&2
    exit 1
fi

bools=(false true)

run_case() {
    local name=$1
    shift

    printf '\n== %s ==\n' "$name"
    "$binary" "$@"
}

for config in "${configs[@]}"; do
    IFS=',' read -r block_warps_m block_warps_n unroll_k repeat_m repeat_n <<<"$config"

    m=$((16 * block_warps_m * repeat_m))
    n=$((16 * block_warps_n * repeat_n))
    k=$((16 * unroll_k))

    for enable_a_wsgr in "${bools[@]}"; do
        for enable_b_prefetch in "${bools[@]}"; do
            full_config="${config},${enable_a_wsgr},${enable_b_prefetch}"

            run_case \
                "${full_config}-checker" \
                -arch rdna35 \
                -kernel-config "$full_config" \
                -m "$m" \
                -n "$n" \
                -k "$k" \
                -input-pattern checker

            run_case \
                "${full_config}-checker-bias" \
                -arch rdna35 \
                -kernel-config "$full_config" \
                -m "$m" \
                -n "$n" \
                -k "$k" \
                -input-pattern checker \
                -bias
        done
    done
done
