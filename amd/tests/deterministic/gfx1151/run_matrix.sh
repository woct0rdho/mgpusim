#!/usr/bin/env bash

set -euo pipefail

usage() {
    printf 'usage: %s <mm_fp16|scaled_mm> <full|anchored>\n' "${0##*/}" >&2
    exit 2
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
hardware_oracle="${tmp_dir}/feather_hardware_oracle"

target=${1:-}
mode=${2:-full}
config_file="${script_dir}/autotune_configs_${target}.txt"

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

# The current FeatherOps build keeps the gfx1151 code objects embedded in the
# host objects. Extract each one so the hardware oracle and the functional
# harness launch exactly the same HSACO.
extract_hsaco() {
    local host_object=$1
    local hsaco_path=$2
    python3 - "$host_object" "$hsaco_path" <<'PYEOF'
import struct
import sys

host_object, hsaco_path = sys.argv[1], sys.argv[2]
data = open(host_object, "rb").read()
if data[:4] != b"\x7fELF":
    raise SystemExit(f"{host_object}: not an ELF file")

e_shoff = struct.unpack("<Q", data[0x28:0x30])[0]
e_shentsize = struct.unpack("<H", data[0x3a:0x3c])[0]
e_shnum = struct.unpack("<H", data[0x3c:0x3e])[0]
e_shstrndx = struct.unpack("<H", data[0x3e:0x40])[0]

def section(index):
    offset = e_shoff + index * e_shentsize
    return struct.unpack("<IIQQQQIIQQ", data[offset:offset + e_shentsize])

string_table = section(e_shstrndx)
section_names = string_table[4]

def section_name(name_offset):
    start = section_names + name_offset
    end = data.index(b"\0", start)
    return data[start:end].decode()

for index in range(e_shnum):
    header = section(index)
    if section_name(header[0]) != ".hip_fatbin":
        continue
    blob = data[header[4]:header[4] + header[5]]
    elf_start = blob.find(b"\x7fELF")
    if elf_start < 0:
        raise SystemExit(f"{host_object}: no embedded ELF in .hip_fatbin")
    open(hsaco_path, "wb").write(blob[elf_start:])
    raise SystemExit(0)

raise SystemExit(f"{host_object}: .hip_fatbin section not found")
PYEOF
}

case "$target" in
    mm_fp16)
        host_object=$(find "$HOME/feather-ops" -name hip_kernel_fp16.cu.o -print -quit)
        ;;
    scaled_mm)
        host_object=$(find "$HOME/feather-ops" -name hip_kernel.cu.o -print -quit)
        ;;
esac
if [[ -z "$host_object" ]]; then
    printf 'Feather host object not found; build the Feather benchmarks first\n' >&2
    exit 1
fi
hsaco_path="${tmp_dir}/${target}.hsaco"
extract_hsaco "$host_object" "$hsaco_path"

run_case() {
    local name=$1
    shift
    local hardware_output="${tmp_dir}/${target}-${name}.bin"
    local metric_base="${tmp_dir}/${target}-${name}-metrics"

    printf '\n== %s ==\n' "$name"
    "$hardware_oracle" -target "$target" -hsaco "$hsaco_path" \
        -output "$hardware_output" "$@"
    "$binary" \
        -disable-rtm \
        -arch rdna35 \
        -metric-file-name "$metric_base" \
        -hardware-output "$hardware_output" \
        -hsaco "$hsaco_path" \
        "$@"
}

run_mm_fp16_cases() {
    local config=$1
    local m=$2
    local n=$3
    local k=$4

    # The A-WSGR, B-prefetch, and tail-free template booleans follow from the
    # tile and the launch shape, so one tile has one specialization.
    run_case \
        "${config}-checker" \
        -kernel-config "$config" \
        -m "$m" \
        -n "$n" \
        -k "$k" \
        -input-pattern checker

    run_case \
        "${config}-checker-bias" \
        -kernel-config "$config" \
        -m "$m" \
        -n "$n" \
        -k "$k" \
        -input-pattern checker \
        -bias
}

run_scaled_mm_case() {
    local name=$1
    local config=$2
    local m=$3
    local n=$4
    local k=$5
    shift 5

    run_case "$name" \
        -kernel-config "$config" \
        -m "$m" \
        -n "$n" \
        -k "$k" \
        "$@"
}

run_scaled_mm_cases() {
    local config=$1
    local m=$2
    local n=$3
    local k=$4
    local tile="$config"

    if [[ "$mode" == anchored ]]; then
        run_scaled_mm_case "${config}-e4m3-bf16" "$tile" "$m" "$n" "$k"
        run_scaled_mm_case "${config}-e5m2-bf16-scale-bias" "$tile" "$m" "$n" \
            "$k" -use-fp8-e5m2 -scale -bias
        run_scaled_mm_case "${config}-e4m3-fp16-scale-bias" "$tile" "$m" "$n" \
            "$k" -output-fp16 -scale -bias
        return
    fi

    local fp8s=(false true)
    local outputs=(false true)
    for use_fp8_e5m2 in "${fp8s[@]}"; do
        for output_fp16 in "${outputs[@]}"; do
            local name="${config}"
            local flags=()

            if [[ "$use_fp8_e5m2" == true ]]; then
                name+="-e5m2"
                flags+=(-use-fp8-e5m2)
            else
                name+="-e4m3"
            fi

            if [[ "$output_fp16" == true ]]; then
                name+="-fp16"
                flags+=(-output-fp16)
            else
                name+="-bf16"
            fi

            run_scaled_mm_case "${name}" "$tile" "$m" "$n" "$k" "${flags[@]}"
            run_scaled_mm_case "${name}-scale-bias" "$tile" "$m" "$n" "$k" \
                "${flags[@]}" -scale -bias
        done
    done
}

configs=()
if [[ "$mode" == anchored ]]; then
    while IFS= read -r config; do
        if [[ -z "$config" || "$config" == \#* ]]; then
            continue
        fi

        configs+=("$config")
        break
    done < "$config_file"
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
    IFS=',' read -r block_warps_m block_warps_n unroll_k repeat_m repeat_n \
        _prefetch <<<"$config"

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
