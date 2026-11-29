# Benchmark Clock Control

## Why

gfx1151 has workload-dependent DPM clocks. Wall-clock comparisons across runs can move by several times even when the microarchitecture does the same work. For timing-model calibration, use a fixed, conservative SCLK and compare cycles where possible. The controller in this directory does not select the 2.9 GHz maximum: high-load sustained operation at that clock can overheat this APU.

The default fixed target is 1500 MHz. The hard safety ceiling in the scripts is 1600 MHz.

## Install the privileged helper

The repository scripts are user-writable and must not receive passwordless sudo. Install a root-owned copy of the small helper instead:

```bash
sudo install -o root -g root -m 0755 \
  amd/tests/deterministic/gfx1151/gpu_clock_helper.sh \
  /usr/local/sbin/gfx1151-clock-helper
```

The helper only controls `/sys/class/drm/card0/device` clock files. It does not run user commands and does not accept arbitrary paths.

## Configure passwordless sudo

Create a sudoers file with `visudo` (replace `wd` with your username if different):

```bash
sudo visudo -f /etc/sudoers.d/gfx1151-clock
```

Add exactly this line:

```sudoers
wd ALL=(root) NOPASSWD: /usr/local/sbin/gfx1151-clock-helper
```

Validate it without a password prompt:

```bash
sudo -n -l /usr/local/sbin/gfx1151-clock-helper
sudo -n /usr/local/sbin/gfx1151-clock-helper status
```

Do not add a passwordless rule for `/home/wd/venv_torch/bin/amd-smi`, the repository script itself, `tee`, or a shell. Those paths are user-writable or provide a broader escape than the fixed helper.

## Usage

All commands are run from the repository root as the normal user:

```bash
# Read-only status
./amd/tests/deterministic/gfx1151/gpu_clock.sh status

# Fixed clock for a benchmark, restored automatically on exit
./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
  ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 1024 --wg-x 256 --grid-x 1 --warmup 5 --iters 10

# Check that normal dynamic mode was restored
./amd/tests/deterministic/gfx1151/gpu_clock.sh verify-auto

# Optional: profile_standard, rejected if the measured clock exceeds 1600 MHz
./amd/tests/deterministic/gfx1151/gpu_clock.sh stable
./amd/tests/deterministic/gfx1151/gpu_clock.sh auto
```

`fixed`, `stable`, and `auto` are also available as separate commands. After a standalone `fixed`, remember to run `auto`. `run` uses an exit trap and always restores automatic mode.

## Memory and fabric clocks

`fixed` changes SCLK only. It does not write MCLK, FCLK, or SOCCLK. Those remain under automatic DPM control. `pp_dpm_mclk` reports 400/800/1000 MHz and `pp_dpm_fclk` reports 400-2000 MHz, but their `pp_dpm_*` files do not carry a current-level star. Use `amd-smi metric --clock` if the current UCLK/FCLK values are needed.

For the register-only WMMA probe, leaving MCLK/FCLK dynamic is intentional: the loop has no VMEM or LDS traffic, and the instruction stream is warm in L1I. Fixing them would add a second power-management variable without testing the compute mechanism. For memory-heavy kernels, first record the dynamic UCLK/FCLK values. Fixing them should be a separate opt-in because it changes the APU power budget and can alter the SCLK ramp. It is not part of `fixed 1500`.

## Clock ramp

The APU does not jump to the requested SCLK immediately. In a test with a 20-workgroup WMMA load, `pp_dpm_sclk` rose from about 600 MHz to about 1480 MHz over roughly four seconds. The fixed target is 1500 MHz. The reported current value can remain slightly below it while the SMU ramps or rounds the frequency. Temperature stayed around 45 C and socket power around 28 W during that test.

`fixed` verifies the `OD_SCLK` request, not that the current clock has already reached the target. `run` also does not create a warmup by itself. A benchmark must provide enough GPU work before its timed samples. Increase its warmup count or repeat the workload warmup until `pp_dpm_sclk` is stable at the target. The WMMA benchmark reports warm and timed SCLK plus min/median/p90/max over per-launch events, so use those values rather than assuming the requested clock. Record the actual clock alongside the result.

`stable` selects the platform's standard pstate, which on this machine was about 607-700 MHz and was not useful as a 1500 MHz substitute. Restore with `auto` after either mode.

## Safety and validation

- `fixed` accepts only 600-1600 MHz and checks the target against the overdrive range.
- `stable` selects `profile_standard`, then immediately restores auto if the reported SCLK is above 1600 MHz.
- `run` installs `EXIT`, `INT`, and `TERM` traps before running the workload.
- `auto` writes `auto`, resets the overdrive values, and prints the resulting state.
- `verify-auto` requires `power_dpm_force_performance_level` to be exactly `auto`, then prints the current SCLK, OD range, temperature, and power.
- While a short workload runs, `gpu_clock.sh watch 1` should show the dynamic SCLK move. A clock pinned at 2900 MHz after `auto`, or a performance level other than `auto`, means the restore did not succeed.

The helper uses the APU overdrive interface to request a continuous SCLK. If `fixed` cannot verify the `OD_SCLK` values, it restores auto and exits without running a workload. Validate the first fixed-clock run with `status` and a short `run` before collecting a benchmark matrix.

## Relation to the timing model

A fixed clock reduces wall-clock variance. It does not replace cycle-normalized validation. Record the measured clock with every run, and compare the simulator and hardware in cycles or same-clock ratios. Fixed-clock results are calibration data, not production-throughput claims.
