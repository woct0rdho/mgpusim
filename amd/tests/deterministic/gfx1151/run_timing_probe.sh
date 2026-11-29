#!/usr/bin/env bash

set -euo pipefail

usage() {
    printf 'usage: %s <mm_fp16|scaled_mm> [output-dir]\n' "${0##*/}" >&2
    exit 2
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../../../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

target=${1:-}
output_dir=${2:-}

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

if [[ -z "$output_dir" ]]; then
    output_dir=$(mktemp -d)
fi

mkdir -p "$output_dir"

(
    cd "$repo_root"
    go build -o "$binary" "$build_target"
)

state_query=$'WITH totals AS (\n'
state_query+=$'    SELECT SUM(value) AS total_wave_cycles\n'
state_query+=$'    FROM mgpusim_metrics\n'
state_query+=$'    WHERE what = "WavefrontState.total_wave_cycles"\n'
state_query+=$'), states AS (\n'
state_query+=$'    SELECT\n'
state_query+=$'        substr(what, length("WavefrontState.") + 1) AS state,\n'
state_query+=$'        SUM(value) AS wave_cycles\n'
state_query+=$'    FROM mgpusim_metrics\n'
state_query+=$'    WHERE what LIKE "WavefrontState.%"\n'
state_query+=$'      AND what NOT LIKE "WavefrontStatePct.%"\n'
state_query+=$'      AND what != "WavefrontState.total_wave_cycles"\n'
state_query+=$'    GROUP BY state\n'
state_query+=$')\n'
state_query+=$'SELECT\n'
state_query+=$'    state,\n'
state_query+=$'    wave_cycles,\n'
state_query+=$'    ROUND(100.0 * wave_cycles / (SELECT total_wave_cycles FROM totals), 3)\n'
state_query+=$'FROM states\n'
state_query+=$'ORDER BY wave_cycles DESC, state ASC;'

driver_time_query=$'SELECT value\n'
driver_time_query+=$'FROM mgpusim_metrics\n'
driver_time_query+=$'WHERE location = "Driver" AND what = "kernel_time"\n'
driver_time_query+=$'LIMIT 1;'

frontend_state_query=$'WITH totals AS (\n'
frontend_state_query+=$'    SELECT SUM(value) AS total_wave_cycles\n'
frontend_state_query+=$'    FROM mgpusim_metrics\n'
frontend_state_query+=$'    WHERE what = "FrontendState.total_wave_cycles"\n'
frontend_state_query+=$'), states AS (\n'
frontend_state_query+=$'    SELECT\n'
frontend_state_query+=$'        substr(what, length("FrontendState.") + 1) AS state,\n'
frontend_state_query+=$'        SUM(value) AS wave_cycles\n'
frontend_state_query+=$'    FROM mgpusim_metrics\n'
frontend_state_query+=$'    WHERE what LIKE "FrontendState.%"\n'
frontend_state_query+=$'      AND what NOT LIKE "FrontendStatePct.%"\n'
frontend_state_query+=$'      AND what != "FrontendState.total_wave_cycles"\n'
frontend_state_query+=$'    GROUP BY state\n'
frontend_state_query+=$')\n'
frontend_state_query+=$'SELECT\n'
frontend_state_query+=$'    state,\n'
frontend_state_query+=$'    wave_cycles,\n'
frontend_state_query+=$'    ROUND(100.0 * wave_cycles / (SELECT total_wave_cycles FROM totals), 3)\n'
frontend_state_query+=$'FROM states\n'
frontend_state_query+=$'ORDER BY wave_cycles DESC, state ASC;'

frontend_activity_query=$'SELECT\n'
frontend_activity_query+=$'    substr(what, length("FrontendActivity.") + 1) AS activity,\n'
frontend_activity_query+=$'    SUM(value) AS total,\n'
frontend_activity_query+=$'    unit\n'
frontend_activity_query+=$'FROM mgpusim_metrics\n'
frontend_activity_query+=$'WHERE what LIKE "FrontendActivity.%"\n'
frontend_activity_query+=$'GROUP BY activity, unit\n'
frontend_activity_query+=$'ORDER BY activity ASC;'

scheduler_query=$'SELECT\n'
scheduler_query+=$'    location,\n'
scheduler_query+=$'    substr(what, length("SchedulerPopulation.") + 1) AS metric,\n'
scheduler_query+=$'    value,\n'
scheduler_query+=$'    unit\n'
scheduler_query+=$'FROM mgpusim_metrics\n'
scheduler_query+=$'WHERE what LIKE "SchedulerPopulation.%"\n'
scheduler_query+=$'ORDER BY location ASC, metric ASC;'

timing_spec_query=$'SELECT\n'
timing_spec_query+=$'    Architecture,\n'
timing_spec_query+=$'    COUNT(*) AS cu_count,\n'
timing_spec_query+=$'    TimingSpec\n'
timing_spec_query+=$'FROM mgpusim_cu_timing_specs\n'
timing_spec_query+=$'GROUP BY Architecture, TimingSpec\n'
timing_spec_query+=$'ORDER BY Architecture, TimingSpec;'

write_summary() {
    local db_path=$1
    local summary_path=$2
    local kernel_time

    kernel_time=$(sqlite3 "$db_path" "$driver_time_query")

    {
        printf 'kernel_time_seconds\t%s\n' "$kernel_time"
        printf 'state\twave_cycles\tpct_total\n'
        sqlite3 -tabs "$db_path" "$state_query"
    } > "$summary_path"
}

write_frontend_summary() {
    local db_path=$1
    local summary_path=$2
    local kernel_time

    kernel_time=$(sqlite3 "$db_path" "$driver_time_query")

    {
        printf 'kernel_time_seconds\t%s\n' "$kernel_time"
        printf 'state\twave_cycles\tpct_total\n'
        sqlite3 -tabs "$db_path" "$frontend_state_query"
        printf 'activity\tvalue\tunit\n'
        sqlite3 -tabs "$db_path" "$frontend_activity_query"
    } > "$summary_path"
}

write_scheduler_summary() {
    local db_path=$1
    local summary_path=$2
    local kernel_time

    kernel_time=$(sqlite3 "$db_path" "$driver_time_query")

    {
        printf 'kernel_time_seconds\t%s\n' "$kernel_time"
        printf 'location\tmetric\tvalue\tunit\n'
        sqlite3 -tabs "$db_path" "$scheduler_query"
    } > "$summary_path"
}

write_timing_spec_summary() {
    local db_path=$1
    local summary_path=$2

    {
        printf 'architecture\tcu_count\ttiming_spec_json\n'
        sqlite3 -tabs "$db_path" "$timing_spec_query"
    } > "$summary_path"
}

run_case() {
    local name=$1
    shift

    local metric_base="$output_dir/${target}-${name}"
    local db_path="${metric_base}.sqlite3"
    local run_log="${metric_base}.run.log"
    local summary_path="${metric_base}.wavefront.tsv"
    local frontend_summary_path="${metric_base}.frontend.tsv"
    local scheduler_summary_path="${metric_base}.scheduler.tsv"
    local timing_spec_summary_path="${metric_base}.timing-spec.tsv"

    printf '\n== %s ==\n' "$name"

    "$binary" \
        -timing \
        -arch gfx1151 \
        -gpu gfx1151 \
        -disable-rtm \
        -report-all \
        -report-frontend-state \
        -report-scheduler-population \
        -report-wavefront-state \
        -metric-file-name "$metric_base" \
        "$@" 2>&1 | tee "$run_log"

    write_summary "$db_path" "$summary_path"
    write_frontend_summary "$db_path" "$frontend_summary_path"
    write_scheduler_summary "$db_path" "$scheduler_summary_path"
    write_timing_spec_summary "$db_path" "$timing_spec_summary_path"

    printf 'wrote %s\n' "$summary_path"
    printf 'wrote %s\n' "$frontend_summary_path"
    printf 'wrote %s\n' "$scheduler_summary_path"
    printf 'wrote %s\n' "$timing_spec_summary_path"
    printf 'wrote %s\n' "$run_log"
    printf '%s\n' '-- front-end --'
    sqlite3 -tabs "$db_path" "$frontend_state_query"
    sqlite3 -tabs "$db_path" "$frontend_activity_query"
    printf '%s\n' '-- scheduler --'
    sqlite3 -tabs "$db_path" "$scheduler_query"
    printf '%s\n' '-- timing-spec --'
    sqlite3 -tabs "$db_path" "$timing_spec_query"
    printf '%s\n' '-- wave-state --'
    sqlite3 -tabs "$db_path" "$state_query"
}

run_mm_fp16_cases() {
    local full_config='1,1,2,1,2,false,false'
    local multiwave_config='1,2,2,1,2,false,false'

    run_case \
        "${full_config}-checker" \
        -kernel-config "$full_config" \
        -m 16 \
        -n 32 \
        -k 32 \
        -input-pattern checker

    run_case \
        "${full_config}-checker-bias" \
        -kernel-config "$full_config" \
        -m 16 \
        -n 32 \
        -k 32 \
        -input-pattern checker \
        -bias

    run_case \
        "supplemental-${multiwave_config}-checker" \
        -kernel-config "$multiwave_config" \
        -m 16 \
        -n 64 \
        -k 32 \
        -input-pattern checker
}

run_scaled_mm_cases() {
    local full_config='1,1,2,1,2,false,false'
    local multiwave_config='1,2,2,1,2,false,false'

    run_case \
        "${full_config}-e4m3" \
        -kernel-config "$full_config" \
        -m 16 \
        -n 32 \
        -k 32

    run_case \
        "${full_config}-e4m3-scale-bias" \
        -kernel-config "$full_config" \
        -m 16 \
        -n 32 \
        -k 32 \
        -scale \
        -bias

    run_case \
        "supplemental-${multiwave_config}-e4m3" \
        -kernel-config "$multiwave_config" \
        -m 16 \
        -n 64 \
        -k 32
}

case "$target" in
    mm_fp16)
        run_mm_fp16_cases
        ;;
    scaled_mm)
        run_scaled_mm_cases
        ;;
esac

printf '\nresults kept in %s\n' "$output_dir"
