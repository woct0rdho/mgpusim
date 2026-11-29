# gfx1151 Profiler Tooling Issues

This note tracks which profiler outputs are trustworthy enough to use while calibrating the gfx1151 emulator with `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/`.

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
  - warning: `ATT decode produced no target CU/SIMD wave instruction records. Emitting zero-hit disassembly only.`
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
- Leading hypothesis for that mechanism: RDNA 3 and 3.5 return VMEM data in issue order across all waves that share the completion queue (AMD's Navi 4 deep dive and Chips and Cheese's wave X / wave Y experiment. RDNA 4 added out-of-order queues). A load wave's `s_waitcnt vmcnt` then waits behind earlier requests of the other load waves, and once more than about four waves have requests in the queue every wait grows with the slowest miss. Test it directly: one pointer-chasing wave and one wave of k independent L0-hit loads per iteration in the same work-group, placed with the placement masks on the same SIMD, the same CU, the other CU, and another WGP. The access ratio of the two waves gives the queue scope, and `SQ_WAIT_CNT_VMVS`, `SQ_VMEM_BUS_STALL`, `TA_ADDR_STALLED_BY_TC_CYCLES`, and `TCP_GL1_TCP_BACK_PRESSURE` against the number of outstanding loads give the depth.
- If TA activity is still needed later, improve the non-windowed validation path before trusting it.
- Collection hygiene: rocprofv3 warns that `power_dpm_force_performance_level` is `auto`. Prefer the fixed-clock wrapper `amd/tests/deterministic/gfx1151/gpu_clock.sh` for repeatable runs. If using `profile_standard` directly, verify that the selected clock is safe before running a sustained workload. ATT traces the first dispatch of a kernel, which is cold (wavewait measured about 46k cycles cold against 39k warm for the same kernel on gfx1100). Use `--kernel-iteration-range` to trace a warm dispatch. Long traces can contain context-switch save/restore packets (`SQ_WAVES_SAVED`/`SQ_WAVES_RESTORED`). `s_delay_alu` is never traced and `s_clause` is sometimes traced as an IMMEDIATE packet, so a trace walk must skip instructions without packets.

## WMMA Scheduler Findings

- `rocprofv3 --att` needs a populated WGP, not just a populated GPU. A one-workgroup launch with `--att-target-cu 0` can miss the selected WGP entirely. Launching `--grid-x 20` and selecting `--att-target-cu 0 --att-simd-select 0` captured every WMMA scheduler kernel. This is expected target selection, not a decoder bug. The zero-hit warning and disassembly fallback are already fixed in the local `~/rocm-systems/` stack.
- ATT is the only source that separated WMMA issue from execution: `duration - stall` is one cycle for a WMMA, while the 33-35 cycles are pipe latency and backpressure. Counter-only calibration would have kept the wrong 32-cycle occupancy model.
- Counter groups above a handful of PMCs fail with `Error 38` (too many counters in one group) for these kernels. Splitting instructions, cycles, and waits into three groups works. A future `rocprofv3` improvement could suggest a legal split automatically, but the current error is actionable enough to keep as a user-facing constraint.
- `--kernel-include-regex` sees the full launch set. `wmma_dualwave_scheduler` does not match `wmma_valu_scheduler_kernel`, `wmma_valu_chain_scheduler_kernel`, or `wmma_valu_novopd_scheduler_kernel`. Use `wmma_.*scheduler`. This is a filtering mistake, not a profiler issue, but it silently produces empty variant directories and should be documented in examples.
- The benchmark launches a warmup, the timed loop, and a verification dispatch. Each rocprofv3 invocation can therefore contain duplicate counter rows for the same kernel. Deduplicate or profile a one-dispatch wrapper before comparing. The current comparison script treats repeated rows as repeat samples only after checking that they are actually separate runs.
- Fixed-clock runs print `performance_level='manual'`. Counters still collect. The warning is about clock policy, not counter validity. Restore `auto` after the run.
- `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, `SQ_WAVES`, `SQC_ICACHE_HITS`, and `SQC_ICACHE_MISSES` were deterministic (`min == max`) over ten fixed-clock runs, and `SQ_WAIT_DELAY_ALU`, `SQ_WAIT_INST_VALU`, and `SQ_WAIT_INST_ANY` also had zero spread across all one-wave-per-SIMD (`wg-x=128`) cases and `valu-512` (with <=0.2% dispatch-phase spread in the other four-wave cases). Subtracting two repeat counts (`repeat=1024` minus `repeat=256`) removes prologue `s_load` jitter from cycle and wait slopes.
- `SQ_WAIT_ANY` (`ATT Idle`, including `SQ_WAIT_DELAY_ALU`, `SQ_WAIT_IFETCH`, and `SQ_WAIT_CNT_LGKM`) and `SQ_WAIT_INST_ANY` (`ATT Stall`, including `SQ_WAIT_INST_VALU`) are disjoint pre-issue versus post-selection wait buckets (`SQ_WAVE_CYCLES = Active + SQ_WAIT_ANY + SQ_WAIT_INST_ANY`). At one wave per SIMD, `SQ_WAIT_INST_VALU` per wave-iteration matches summed ATT `stall` to within 0.5 cycles.
- PC sampling is supported on gfx1151 only with `--pc-sampling-method stochastic --pc-sampling-unit cycles` and a power-of-two interval of at least 256. The CLI currently rejects `cycles` before checking the availability table and reports a generic unsupported-configuration error. A quick upstream fix would print the supported range from `rocprofv3-avail info --pc-sampling` when validation fails.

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
