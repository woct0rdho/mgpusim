# gfx1151 Profiler Tooling Issues

This note tracks which profiler outputs are trustworthy enough to use while calibrating the gfx1151 emulator with `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/`.

See the [overall emulator plan](plan.md) for project direction and the [load/WMMA microkernel plan](load-wmma-dualwave-scheduler.md) for correctness coverage, model questions, and test commands.

## What Works

- Counter discovery on gfx1151 is usable:
  - `rocprofv3-avail list --pmc`
  - `rocprofv3-avail info --pmc`
  - `rocprofv3-avail pmc-check`
- Dispatch-windowed counters that are currently useful for this microbenchmark:
  - `SQ_WAVES_sum`
  - `Wavefronts`
  - `VALUInsts`
  - `L2CacheHit`
  - `SQ_INSTS_FLAT`
  - `SALUInsts`
  - `SQ_WAVE_CYCLES`
  - `SQ_BUSY_CYCLES`
  - `GL2C_MISS_sum`
  - `FETCH_SIZE`
- Stochastic PC sampling DB output is now usable for the same decoded fields as CSV on the local `~/rocm-systems/` stack:
  - `wave_issued_instruction`
  - `instruction_type`
  - `stall_reason`
  - `wave_count`
  - internal RocPD `schema_version` remains `4`.
- ATT detailed decode is usable when the selected target CU/SIMD catches a wave:
  - validated artifact: `/tmp/opencode/att_mgpusim_grid64_postpatch/`
  - command shape: `--load-wave-mask 0x33 --grid-x 64 --repeat-groups 1024 --warmup 0 --iters 1`
  - `stats_*.csv` contains decoded `load_wmma_dualwave_scheduler_kernel` instructions with non-zero hit/latency data, including `global_load_b128` and `s_waitcnt vmcnt(0)`.
- ATT target misses are now diagnosed instead of silently producing unusable output:
  - warning: `ATT decode produced no target CU/SIMD wave instruction records; emitting zero-hit disassembly only.`
  - `stats_*.csv` and `code.json` contain zero-hit disassembly for the occupancy-reported kernel instead of old `code:null` / header-only output.
  - zero-hit rows confirm code-object mapping but are not instruction-timing data.
- `TA_TA_BUSY` and `MemUnitBusy` are guarded correctly for dispatch counting:
  - `TA_TA_BUSY` does not support perf windowing.
  - `MemUnitBusy` depends on `TA_TA_BUSY`.
  - `rocprofv3 --stats` uses per-dispatch perf windows, so the current local tool warns and skips these instead of returning misleading sparse `0.0` values.

## Practical Guidance

- Prefer dispatch counters over TA-based probes for this kernel.
- Prefer stochastic PC sampling over ATT if sampled-PC distributions are needed.
- Use ATT when per-instruction timeline/stall data is needed. For tiny dispatches such as the original one-workgroup shape, increase the grid enough to occupy the selected target or sweep `--att-target-cu` / `--att-simd-select`.
- If ATT warns about no target CU/SIMD wave instruction records, the emitted zero-hit disassembly is not timing data. Rerun with a larger workload or a different target CU/SIMD.
- If source-line comments are needed from PC sampling, rebuild the benchmark with debug info first. The current `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh` uses `-O3` only and does not add `-g`.
- Some counter names from older docs still do not appear on this gfx1151 stack, e.g. `MemUnitStalled`, `FlatVMemInsts`, and `FetchSize`. Use `rocprofv3-avail` on this machine as the source of truth.
- For timing-model calibration on this microbenchmark, start with:
  - `SQ_INSTS_FLAT`
  - `SALUInsts`
  - `SQ_WAVE_CYCLES`
  - `SQ_BUSY_CYCLES`
  - `GL2C_MISS_sum`
  - `FETCH_SIZE`
- Treat the missing mechanism as a wave-lifetime / backpressure effect, not as extra hidden memory traffic.
- If TA activity is still needed later, improve the non-windowed validation path before trusting it.

## Findings

- `mask17` and `mask33` stay in the fast `4`-load regime.
- Default `load-wave-count=5` and `mask37` stay in the slow `>4`-load regime.
- From `mask33` to `mask37` on hardware:
  - `SQ_INSTS_FLAT`, `SALUInsts`, `VALUInsts`, `GL2C_MISS_sum`, and `FETCH_SIZE` scale by about `1.25x`
  - `SQ_WAVE_CYCLES` and `SQ_BUSY_CYCLES` scale by about `1.56x` relative to that work increase
- Interpretation:
  - the slow regime is not explained by occupancy changes or hidden extra fetch traffic
  - the dominant missing mechanism is that waves stay alive much longer once active load waves exceed `4`
  - same-SIMD pair placement matters much less than the `>4` active-load-wave threshold

## Remaining Issues

### Non-Windowed `TA_TA_BUSY` is Still Low Confidence

- The device-counting path can return non-zero `TA_TA_BUSY` values on this machine.
- But it is not yet trustworthy for `mask33` vs `mask37` conclusions:
  - repeated `mask33` runs return non-zero `TA_TA_BUSY`
  - repeated `mask37` runs return `0` in all `TA_TA_BUSY` lanes
  - the same `mask37` runs still show non-zero control counters such as `SQ_WAVES_sum` and `GRBM_GUI_ACTIVE`
- So TA activity should not currently drive the timing model.

### ATT Targeting Tiny Dispatches Remains a Sampling Limitation

- The original one-workgroup `mask33` shape can still miss the selected detailed ATT target CU/SIMD. Current tooling now makes this obvious and emits zero-hit disassembly, but instruction timing still requires a target that actually sees a wave.
- If exact one-workgroup tracing is required, sweep target CU/SIMD and keep the run isolated. A sequential sweep found `--att-target-cu 0 --att-simd-select 0x0` can capture this shape, but repeated runs can still miss because the dispatch is very small.
