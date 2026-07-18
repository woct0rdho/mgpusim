#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../../.." && pwd)
config_file="${script_dir}/../gfx1151/autotune_configs.txt"
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

binary="$tmp_dir/scaled_mm_gfx1151"

(
    cd "$repo_root"
    go build -o "$binary" ./amd/tests/deterministic/scaled_mm_gfx1151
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
        for use_fp8_e5m2 in "${bools[@]}"; do
            full_config="${config},${enable_a_wsgr},${use_fp8_e5m2}"
            fp8_name=e4m3
            if [[ "$use_fp8_e5m2" == true ]]; then
                fp8_name=e5m2
            fi

            run_case \
                "${full_config}-${fp8_name}" \
                -arch rdna35 \
                -kernel-config "$full_config" \
                -m "$m" \
                -n "$n" \
                -k "$k"

            run_case \
                "${full_config}-${fp8_name}-scale-bias" \
                -arch rdna35 \
                -kernel-config "$full_config" \
                -m "$m" \
                -n "$n" \
                -k "$k" \
                -scale \
                -bias
        done
    done
done
