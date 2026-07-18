#!/usr/bin/env bash

set -euo pipefail

usage() {
    printf 'usage: %s <mm_fp16|scaled_mm> <full|anchored>\n' "${0##*/}" >&2
    exit 2
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../../.." && pwd)
config_file="${script_dir}/autotune_configs.txt"
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
hardware_oracle="${tmp_dir}/feather_hardware_oracle"

target=${1:-}
mode=${2:-full}

case "$target" in
    mm_fp16)
        binary="$tmp_dir/mm_fp16_gfx1151"
        build_target="./amd/tests/deterministic/mm_fp16_gfx1151"
        ;;
    scaled_mm)
        binary="$tmp_dir/scaled_mm_gfx1151"
        build_target="./amd/tests/deterministic/scaled_mm_gfx1151"
        ;;
    *)
        usage
        ;;
esac

case "$mode" in
    full|anchored)
        ;;
    *)
        usage
        ;;
esac

(
    cd "$repo_root"
    go build -o "$binary" "$build_target"
)

hipcc -std=c++17 -O2 -o "$hardware_oracle" \
    "${script_dir}/feather_hardware_oracle.cpp"

run_case() {
    local name=$1
    shift
    local hardware_output="${tmp_dir}/${target}-${name}.bin"
    local metric_base="${tmp_dir}/${target}-${name}-metrics"

    printf '\n== %s ==\n' "$name"
    "$hardware_oracle" -target "$target" -output "$hardware_output" "$@"
    "$binary" \
        -disable-rtm \
        -arch rdna35 \
        -metric-file-name "$metric_base" \
        -hardware-output "$hardware_output" \
        "$@"
}

run_mm_fp16_cases() {
    local config=$1
    local m=$2
    local n=$3
    local k=$4

    if [[ "$mode" == anchored ]]; then
        local full_config="${config},false,false"
        run_case \
            "${full_config}-checker" \
            -kernel-config "$full_config" \
            -m "$m" \
            -n "$n" \
            -k "$k" \
            -input-pattern checker

        run_case \
            "${full_config}-checker-bias" \
            -kernel-config "$full_config" \
            -m "$m" \
            -n "$n" \
            -k "$k" \
            -input-pattern checker \
            -bias
        return
    fi

    local bools=(false true)
    for enable_a_wsgr in "${bools[@]}"; do
        for enable_b_prefetch in "${bools[@]}"; do
            local full_config="${config},${enable_a_wsgr},${enable_b_prefetch}"

            run_case \
                "${full_config}-checker" \
                -kernel-config "$full_config" \
                -m "$m" \
                -n "$n" \
                -k "$k" \
                -input-pattern checker

            run_case \
                "${full_config}-checker-bias" \
                -kernel-config "$full_config" \
                -m "$m" \
                -n "$n" \
                -k "$k" \
                -input-pattern checker \
                -bias
        done
    done
}

run_scaled_mm_cases() {
    local config=$1
    local m=$2
    local n=$3
    local k=$4

    if [[ "$mode" == anchored ]]; then
        local bf16_config="${config},false,false,false"
        run_case \
            "${bf16_config}-e4m3-bf16" \
            -kernel-config "$bf16_config" \
            -m "$m" \
            -n "$n" \
            -k "$k"

        local e5m2_config="${config},false,true,false"
        run_case \
            "${e5m2_config}-e5m2-bf16-scale-bias" \
            -kernel-config "$e5m2_config" \
            -m "$m" \
            -n "$n" \
            -k "$k" \
            -scale \
            -bias

        local fp16_config="${config},false,false,true"
        run_case \
            "${fp16_config}-e4m3-fp16-scale-bias" \
            -kernel-config "$fp16_config" \
            -m "$m" \
            -n "$n" \
            -k "$k" \
            -scale \
            -bias
        return
    fi

    local bools=(false true)
    for enable_a_wsgr in "${bools[@]}"; do
        for use_fp8_e5m2 in "${bools[@]}"; do
            for output_fp16 in "${bools[@]}"; do
                local full_config="${config},${enable_a_wsgr},${use_fp8_e5m2},${output_fp16}"
                local fp8_name=e4m3
                if [[ "$use_fp8_e5m2" == true ]]; then
                    fp8_name=e5m2
                fi
                local output_name=bf16
                if [[ "$output_fp16" == true ]]; then
                    output_name=fp16
                fi

                run_case \
                    "${full_config}-${fp8_name}-${output_name}" \
                    -kernel-config "$full_config" \
                    -m "$m" \
                    -n "$n" \
                    -k "$k"

                run_case \
                    "${full_config}-${fp8_name}-${output_name}-scale-bias" \
                    -kernel-config "$full_config" \
                    -m "$m" \
                    -n "$n" \
                    -k "$k" \
                    -scale \
                    -bias
            done
        done
    done
}

configs=()
if [[ "$mode" == anchored ]]; then
    configs+=("1,1,2,1,2")
else
    while IFS= read -r config; do
        if [[ -z "$config" || "$config" == \#* ]]; then
            continue
        fi

        configs+=("$config")
    done < "$config_file"
fi

if [[ ${#configs[@]} -eq 0 ]]; then
    printf 'no autotune configs loaded from %s\n' "$config_file" >&2
    exit 1
fi

for config in "${configs[@]}"; do
    IFS=',' read -r block_warps_m block_warps_n unroll_k repeat_m repeat_n <<<"$config"

    m=$((16 * block_warps_m * repeat_m))
    n=$((16 * block_warps_n * repeat_n))
    k=$((16 * unroll_k))

    case "$target" in
        mm_fp16)
            run_mm_fp16_cases "$config" "$m" "$n" "$k"
            ;;
        scaled_mm)
            run_scaled_mm_cases "$config" "$m" "$n" "$k"
            ;;
    esac
done
