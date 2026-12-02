#!/usr/bin/env bash
# User-facing clock control for gfx1151 timing measurements.
#
# The write operations use the root-owned helper installed at
# /usr/local/sbin/gfx1151-clock-helper. See
# ~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md for setup.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPER="${GFX1151_CLOCK_HELPER:-/usr/local/sbin/gfx1151-clock-helper}"
REPO_HELPER="$SCRIPT_DIR/gpu_clock_helper.sh"
CARD="/sys/class/drm/card0/device"
DEFAULT_TARGET_MHZ=1500
MAX_SAFE_MHZ=2600

usage() {
    cat <<'EOF'
usage: gpu_clock.sh <command> [options]

Commands:
  status                 Print the current DPM level, clocks, OD range, and sensors.
  fixed [MHz]            Set a fixed SCLK (default 1500 for calibration; the
                         throughput records use 2500; maximum 2600).
  stable                 Select profile_standard, rejecting it if it exceeds 2600 MHz.
  run [--target MHz] -- <command>
                         Set a fixed clock, run <command>, and always restore auto.
  auto                   Restore automatic DPM and reset clock overdrive.
  verify-auto            Check that dynamic DPM is active and print the current state.
  watch [seconds]        Print the current level/clock/sensors every few seconds.
  help                   Show this message.

The safe fixed-clock range is 600..2600 MHz, matching the helper. Use 1500 MHz
for cycle-model calibration and 2500 MHz for throughput records. This script
deliberately refuses 2.9 GHz, which draws 125-128 W and throttles back to about
2550 MHz anyway.

Install the root-owned helper and passwordless sudo rule first; fixed, stable,
run, auto, and dynamic use `sudo -n` and will not prompt for a password. `run`
restores `dynamic` on exit, because `auto` alone leaves the overdrive pstate
latched and the APU idling at the pinned clock.
EOF
}

die() {
    echo "gpu_clock.sh: $*" >&2
    exit 1
}

require_installed_helper() {
    [[ -x "$HELPER" ]] || die "root helper not installed at $HELPER; see ~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md"
}

require_sudo_helper() {
    require_installed_helper
    if ! sudo -n "$HELPER" status >/dev/null 2>&1; then
        die "passwordless sudo for $HELPER is not configured; see ~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md"
    fi
}

require_admin_helper() {
    require_sudo_helper
}

read_status() {
    if [[ -x "$HELPER" ]]; then
        "$HELPER" status
    elif [[ -x "$REPO_HELPER" ]]; then
        "$REPO_HELPER" status
    else
        die "no gfx1151 clock helper found"
    fi
}

read_level() {
    cat "$CARD/power_dpm_force_performance_level" 2>/dev/null || true
}

read_od_range() {
    awk '/^SCLK:/ {
        gsub(/Mhz/, "");
        print $2 "/" $3 " MHz";
        exit
    }' "$CARD/pp_od_clk_voltage" 2>/dev/null || true
}

read_sclk() {
    awk '/\*/ {
        gsub(/Mhz/, "");
        print $2;
        exit
    }' "$CARD/pp_dpm_sclk" 2>/dev/null || true
}

read_sensor() {
    local hw name
    for hw in /sys/class/hwmon/hwmon*; do
        [[ -r "$hw/name" ]] || continue
        name=$(cat "$hw/name") || continue
        [[ "$name" == "amdgpu" ]] || continue
        if [[ -r "$hw/temp1_input" ]]; then
            printf 'temperature: %s.%s C\n' \
                "$(( $(cat "$hw/temp1_input") / 1000 ))" \
                "$(( ($(cat "$hw/temp1_input") / 100) % 10 ))"
        fi
        if [[ -r "$hw/power1_average" ]]; then
            printf 'power: %s.%s W\n' \
                "$(( $(cat "$hw/power1_average") / 1000000 ))" \
                "$(( ($(cat "$hw/power1_average") / 100000) % 10 ))"
        fi
    done
}

cmd_status() {
    read_status
}

cmd_fixed() {
    local target="${1:-$DEFAULT_TARGET_MHZ}"
    [[ "$target" =~ ^[0-9]+$ ]] || die "fixed requires an integer MHz value"
    (( target >= 600 && target <= MAX_SAFE_MHZ )) ||
        die "refusing ${target} MHz; the safe range is 600..${MAX_SAFE_MHZ} MHz"
    require_admin_helper
    sudo -n "$HELPER" fixed "$target"
    echo "gpu_clock.sh: note: the APU ramps to the fixed SCLK under load; warm up the benchmark before timed samples." >&2
    read_status
}

cmd_stable() {
    require_admin_helper
    sudo -n "$HELPER" stable
    read_status
}

cmd_auto() {
    require_admin_helper
    sudo -n "$HELPER" auto
    read_status
}

cmd_verify_auto() {
    local level od
    level=$(read_level)
    od=$(read_od_range)

    if [[ "$level" != "auto" ]]; then
        echo "DYNAMIC MODE: no (performance level is '$level')" >&2
        return 1
    fi

    echo "DYNAMIC MODE: yes"
    echo "performance_level: $level"
    echo "current_sclk: $(read_sclk) MHz"
    echo "od_range: ${od:-unknown}"
    read_sensor
    echo "Run a short GPU workload and sample pp_dpm_sclk to confirm that the clock moves."
}

cmd_run() {
    local target="$DEFAULT_TARGET_MHZ"
    if [[ "${1:-}" == "--target" ]]; then
        [[ -n "${2:-}" ]] || die "--target requires a value"
        target="$2"
        shift 2
    fi
    [[ "${1:-}" == "--" ]] || die "run requires '--' before the command"
    shift
    (($# > 0)) || die "run requires a command"

    require_admin_helper
    sudo -n "$HELPER" fixed "$target"

    restore() {
        local rc=$?
        trap - EXIT INT TERM
        set +e
        echo "gpu_clock.sh: restoring dynamic mode" >&2
        sudo -n "$HELPER" dynamic >/dev/null
        "$SCRIPT_DIR/gpu_clock.sh" verify-auto >/dev/null || true
        exit "$rc"
    }
    trap restore EXIT INT TERM

    "$@"
}

cmd_watch() {
    local interval="${1:-2}"
    [[ "$interval" =~ ^[0-9]+$ ]] || die "watch interval must be an integer number of seconds"
    while true; do
        printf '%s level=%s sclk=%s\n' \
            "$(date +%H:%M:%S)" "$(read_level)" "$(read_sclk)"
        read_sensor
        sleep "$interval"
    done
}

main() {
    local command="${1:-help}"
    shift || true

    case "$command" in
        status) cmd_status ;;
        fixed) cmd_fixed "$@" ;;
        stable) cmd_stable ;;
        auto) cmd_auto ;;
        dynamic) require_admin_helper; sudo -n "$HELPER" dynamic ;;
        verify-auto) cmd_verify_auto ;;
        run) cmd_run "$@" ;;
        watch) cmd_watch "$@" ;;
        help|-h|--help) usage ;;
        *)
            usage >&2
            die "unknown command: $command"
            ;;
    esac
}

main "$@"
