#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

printf '== Anchored FP16 gfx1151 sweep ==\n'
"${script_dir}/run_matrix.sh" mm_fp16 anchored

printf '\n== Anchored mixed gfx1151 sweep ==\n'
"${script_dir}/run_matrix.sh" scaled_mm anchored
