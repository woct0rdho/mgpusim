#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
SRC="$SCRIPT_DIR/lds_fragment_probe.hip.cpp"
OBJ_OUT="$BUILD_DIR/lds_fragment_probe.cuda.o"
OUT="$BUILD_DIR/lds_fragment_probe"
OBJ_CU="$BUILD_DIR/lds_fragment_probe_cu.cuda.o"
OUT_CU="$BUILD_DIR/lds_fragment_probe_cu"

if [[ -z "${ROCM_PATH:-}" ]]; then
  if ! command -v hipcc >/dev/null 2>&1; then
    echo "ROCM_PATH is not set and hipcc is not in PATH" >&2
    exit 1
  fi
  ROCM_PATH="$(cd "$(dirname "$(command -v hipcc)")/.." && pwd)"
fi
HIPCC_BIN="${HIPCC:-$(command -v hipcc)}"
mkdir -p "$BUILD_DIR"

for mode in wgp cu; do
  obj="$OBJ_OUT"
  exe="$OUT"
  flags=()
  if [[ "$mode" == "cu" ]]; then
    obj="$OBJ_CU"
    exe="$OUT_CU"
    flags+=(-mcumode)
  fi
  "$HIPCC_BIN" --offload-arch=gfx1151 -O3 -std=c++17 "${flags[@]}" \
    "$SRC" -c -o "$obj"
  "$HIPCC_BIN" --offload-arch=gfx1151 -O3 -std=c++17 "${flags[@]}" \
    "$obj" -o "$exe"
done
echo "Built $OBJ_OUT and $OBJ_CU"
