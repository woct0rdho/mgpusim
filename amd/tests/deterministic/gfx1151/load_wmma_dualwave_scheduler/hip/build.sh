#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
KERNEL_SRC="$SCRIPT_DIR/kernel.hip.cpp"
BENCH_SRC="$SCRIPT_DIR/benchmark.cpp"
OBJ_OUT="$BUILD_DIR/load_wmma_dualwave_scheduler.cuda.o"
BENCH_OUT="$BUILD_DIR/benchmark_load_wmma_dualwave_scheduler"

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
  "$KERNEL_SRC" \
  -c \
  -o "$OBJ_OUT"

"$HIPCC_BIN" \
  --offload-arch=gfx1151 \
  -O3 \
  -std=c++17 \
  "$OBJ_OUT" \
  "$BENCH_SRC" \
  -o "$BENCH_OUT"

echo "Built $OBJ_OUT"
echo "Built $BENCH_OUT"
