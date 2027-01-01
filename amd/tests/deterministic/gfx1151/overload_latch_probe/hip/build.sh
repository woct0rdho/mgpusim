#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
SRC="$SCRIPT_DIR/overload_latch_probe.hip.cpp"
OBJ_OUT="$BUILD_DIR/overload_latch_probe.cuda.o"
OUT="$BUILD_DIR/overload_latch_probe"

if [[ -z "${ROCM_PATH:-}" ]]; then
  if ! command -v hipcc >/dev/null 2>&1; then
    echo "ROCM_PATH is not set and hipcc is not in PATH" >&2
    exit 1
  fi
  ROCM_PATH="$(cd "$(dirname "$(command -v hipcc)")/.." && pwd)"
fi

HIPCC_BIN="${HIPCC:-$(command -v hipcc)}"

mkdir -p "$BUILD_DIR"

"$HIPCC_BIN" \
  --offload-arch=gfx1151 \
  -O3 \
  -std=c++17 \
  "$SRC" \
  -c \
  -o "$OBJ_OUT"

"$HIPCC_BIN" \
  --offload-arch=gfx1151 \
  -O3 \
  -std=c++17 \
  "$OBJ_OUT" \
  -o "$OUT"

echo "Built $OBJ_OUT"
echo "Built $OUT"
