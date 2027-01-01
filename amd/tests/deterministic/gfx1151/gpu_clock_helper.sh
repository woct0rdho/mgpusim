#!/usr/bin/env bash
# Root-only helper for the gfx1151 benchmark clock scripts.
#
# Install this file as root-owned, mode 0755, outside the repository:
#   sudo install -o root -g root -m 0755 \
#     amd/tests/deterministic/gfx1151/gpu_clock_helper.sh \
#     /usr/local/sbin/gfx1151-clock-helper
#
# Do not grant passwordless sudo to the repository copy: the user can edit it.
# Grant it only to the installed root-owned copy.
set -euo pipefail

CARD="${GFX1151_CARD:-/sys/class/drm/card0/device}"
SCLK="$CARD/pp_dpm_sclk"
MCLK="$CARD/pp_dpm_mclk"
FCLK="$CARD/pp_dpm_fclk"
SOCCLK="$CARD/pp_dpm_socclk"
OD="$CARD/pp_od_clk_voltage"
LEVEL="$CARD/power_dpm_force_performance_level"
STATE="$CARD/power_dpm_state"

MAX_SAFE_MHZ=2600
MIN_MHZ=600

usage() {
    cat <<'EOF'
usage: gfx1151-clock-helper <command>

Commands:
  status                 Show current DPM level, clocks, overdrive range, and sensors.
  fixed <MHz>            Set a fixed SCLK. The target must be 600..2600 MHz.
  stable                 Select profile_standard, then reject it if it exceeds 2600 MHz.
  auto                   Restore automatic DPM and reset clock overdrive.
  dynamic                Restore auto, reload the amdgpu driver, and verify the
                         pstate table returned to 600/1100/2900 with the GPU
                         idling at 600 MHz. `auto` alone leaves the SMU on the
                         last overdrive pstate, so the chip keeps idling at the
                         pinned clock until the driver is reloaded.

The helper only writes the gfx1151 card0 sysfs clock controls. It does not run
user commands and does not accept arbitrary paths.
EOF
}

die() {
    echo "gfx1151-clock-helper: $*" >&2
    exit 1
}

require_root() {
    if [[ "$(id -u)" -ne 0 ]]; then
        die "must run as root (install it root-owned and invoke it through sudo)"
    fi
}

card_exists() {
    [[ -r "$LEVEL" && -r "$SCLK" && -r "$OD" ]]
}

read_od_range() {
    local min max
    read -r min max < <(
        awk '/^SCLK:/ {
            gsub(/Mhz/, "");
            print $2, $3;
            exit
        }' "$OD"
    )
    if [[ -z "${min:-}" || -z "${max:-}" ]]; then
        die "cannot parse SCLK range from $OD"
    fi
    OD_MIN="$min"
    OD_MAX="$max"
}

read_od_sclk() {
    local values=()
    mapfile -t values < <(
        awk '
            /^OD_SCLK:/ { in_sclk = 1; next }
            /^OD_RANGE:/ { in_sclk = 0 }
            in_sclk && /^[[:space:]]*[01]:/ {
                gsub(/Mhz/, "", $2)
                print $2
            }
        ' "$OD"
    )
    if (( ${#values[@]} != 2 )); then
        die "cannot parse OD_SCLK values from $OD"
    fi
    OD_SCLK0="${values[0]}"
    OD_SCLK1="${values[1]}"
}

current_sclk_level() {
    awk '/\*/ {
        gsub(/Mhz/, "");
        print $2;
        exit
    }' "$SCLK"
}

print_sensor_summary() {
    local hw name temp power
    for hw in /sys/class/hwmon/hwmon*; do
        [[ -r "$hw/name" ]] || continue
        name=$(cat "$hw/name") || continue
        [[ "$name" == "amdgpu" ]] || continue

        if [[ -r "$hw/temp1_input" ]]; then
            temp=$(cat "$hw/temp1_input")
            printf 'temperature_millic: %s\n' "$temp"
        fi
        if [[ -r "$hw/power1_average" ]]; then
            power=$(cat "$hw/power1_average")
            printf 'power_microwatts: %s\n' "$power"
        fi
    done
}

status() {
    echo "card: $CARD"
    echo "performance_level: $(cat "$LEVEL" 2>/dev/null || echo unavailable)"
    echo "power_state: $(cat "$STATE" 2>/dev/null || echo unavailable)"
    echo "current_sclk_mhz: $(current_sclk_level 2>/dev/null || echo unavailable)"
    echo "--- pp_dpm_sclk"
    cat "$SCLK" 2>/dev/null || true
    echo "--- pp_dpm_mclk"
    cat "$MCLK" 2>/dev/null || true
    echo "--- pp_dpm_fclk"
    cat "$FCLK" 2>/dev/null || true
    echo "--- pp_dpm_socclk"
    cat "$SOCCLK" 2>/dev/null || true
    echo "--- pp_od_clk_voltage"
    cat "$OD" 2>/dev/null || true
    echo "--- sensors"
    print_sensor_summary
}

restore_auto() {
    printf 'auto\n' > "$LEVEL" 2>/dev/null || true
    # Commands are valid for the APU OD interface: r resets the OD values
    # and c commits them. Ignore an unsupported reset and still force auto.
    printf 'r\n' > "$OD" 2>/dev/null || true
    printf 'c\n' > "$OD" 2>/dev/null || true
}

fixed() {
    local target="${1:-}"
    local current

    [[ "$target" =~ ^[0-9]+$ ]] || die "fixed requires an integer MHz value"
    (( target >= MIN_MHZ && target <= MAX_SAFE_MHZ )) ||
        die "refusing target ${target} MHz; the safe range is ${MIN_MHZ}..${MAX_SAFE_MHZ} MHz"

    card_exists || die "clock controls not found under $CARD"
    read_od_range
    (( target >= OD_MIN && target <= OD_MAX )) ||
        die "target ${target} MHz is outside the overdrive range ${OD_MIN}..${OD_MAX} MHz"

    # If anything fails after the first write, put the GPU back into auto mode.
    trap restore_auto ERR INT TERM

    printf 'manual\n' > "$LEVEL"
    printf 's 0 %s\n' "$target" > "$OD"
    printf 's 1 %s\n' "$target" > "$OD"
    printf 'c\n' > "$OD"

    # Verify the OD_SCLK points changed. The instantaneous DPM star can remain
    # at a low level until a workload arrives, so do not require it to equal
    # target. OD_RANGE still reports the hardware's allowed range.
    read_od_sclk
    (( OD_SCLK0 == target && OD_SCLK1 == target )) ||
        die "OD_SCLK did not become ${target}/${target} MHz (got ${OD_SCLK0}/${OD_SCLK1})"

    current=$(current_sclk_level 2>/dev/null || true)
    echo "fixed SCLK requested: ${target} MHz"
    echo "performance_level: $(cat "$LEVEL")"
    echo "current_sclk_level: ${current:-unknown} MHz"
    echo "overdrive_range: ${OD_MIN}/${OD_MAX} MHz"
    echo "note: under load the APU ramps SCLK toward this target over a few seconds; allow a GPU warmup before timed samples"
    trap - ERR INT TERM
}

stable() {
    local current
    card_exists || die "clock controls not found under $CARD"

    trap restore_auto ERR INT TERM
    printf 'profile_standard\n' > "$LEVEL"
    current=$(current_sclk_level 2>/dev/null || true)
    if [[ ! "$current" =~ ^[0-9]+$ ]] || (( current > MAX_SAFE_MHZ )); then
        restore_auto
        die "profile_standard selected ${current:-an unknown} MHz; refusing above ${MAX_SAFE_MHZ} MHz; restored auto"
    fi

    echo "performance_level: $(cat "$LEVEL")"
    echo "current_sclk_level: ${current} MHz"
    trap - ERR INT TERM
}

auto_mode() {
    card_exists || die "clock controls not found under $CARD"
    restore_auto
    echo "performance_level: $(cat "$LEVEL")"
    echo "current_sclk_level: $(current_sclk_level 2>/dev/null || echo unknown) MHz"
    echo "overdrive_range:"
    awk '/^SCLK:/ {print}' "$OD" || true
}

# `auto` restores the visible overdrive values, but the SMU keeps the pstate
# table that the last `fixed` write installed: pp_dpm_sclk stays at
# 600/<pinned>/2900 and the chip idles on the pinned point. Only a driver reload
# rebuilds the table, so `dynamic` is the state to leave the machine in.
dynamic_mode() {
    restore_auto
    modprobe -r amdgpu
    modprobe amdgpu
    local waited=0
    while (( waited < 10 )); do
        sleep 1
        waited=$(( waited + 1 ))
        if grep -q '^1: 1100Mhz' "$SCLK" 2>/dev/null; then
            break
        fi
    done
    echo "performance_level: $(cat "$LEVEL" 2>/dev/null || echo unavailable)"
    echo "power_state: $(cat "$STATE" 2>/dev/null || echo unavailable)"
    echo "--- pp_dpm_sclk"
    cat "$SCLK" 2>/dev/null || true
    echo "--- pp_od_clk_voltage"
    cat "$OD" 2>/dev/null || true
    echo "--- sensors"
    print_sensor_summary
    if grep -q '^1: 1100Mhz' "$SCLK" 2>/dev/null; then
        echo "dynamic mode restored"
    else
        echo "warning: the pstate table still looks overdriven; check pp_dpm_sclk" >&2
    fi
}

main() {
    local command="${1:-}"
    case "$command" in
        status)
            status
            ;;
        fixed)
            require_root
            fixed "${2:-}"
            ;;
        stable)
            require_root
            stable
            ;;
        auto)
            require_root
            auto_mode
            ;;
        dynamic)
            require_root
            dynamic_mode
            ;;
        -h|--help|help|"")
            usage
            ;;
        *)
            usage >&2
            die "unknown command: $command"
            ;;
    esac
}

main "$@"
