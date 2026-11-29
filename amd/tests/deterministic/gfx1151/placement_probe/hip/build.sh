#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
SRC="$SCRIPT_DIR/placement_probe.hip.cpp"

if [[ -z "${ROCM_PATH:-}" ]]; then
  if ! command -v hipcc >/dev/null 2>&1; then
    echo "ROCM_PATH is not set and hipcc is not in PATH" >&2
    exit 1
  fi
  ROCM_PATH="$(cd "$(dirname "$(command -v hipcc)")/.." && pwd)"
fi

HIPCC_BIN="${HIPCC:-$(command -v hipcc)}"

mkdir -p "$BUILD_DIR"

build_variant() {
  local suffix="$1"
  shift

  local obj_out="$BUILD_DIR/placement_probe${suffix}.cuda.o"
  local out="$BUILD_DIR/placement_probe${suffix}"

  "$HIPCC_BIN" \
    --offload-arch=gfx1151 \
    -O3 \
    -std=c++17 \
    "$@" \
    "$SRC" \
    -c \
    -o "$obj_out"

  "$HIPCC_BIN" \
    --offload-arch=gfx1151 \
    -O3 \
    -std=c++17 \
    "$@" \
    "$obj_out" \
    -o "$out"

  echo "Built $obj_out"
  echo "Built $out"
}

# WGP mode is the compiler default (workgroup_processor_mode=1).
build_variant "" ""

# CU mode sets workgroup_processor_mode=0.
build_variant "_cu" "-mcumode"
