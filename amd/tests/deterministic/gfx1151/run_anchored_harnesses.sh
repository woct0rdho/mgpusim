#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

printf '== Anchored FP16 gfx1151 sweep ==\n'
"${script_dir}/../mm_fp16_gfx1151/run_all_autotune_configs.sh"

printf '\n== Anchored mixed gfx1151 sweep ==\n'
"${script_dir}/../scaled_mm_gfx1151/run_all_autotune_configs.sh"
