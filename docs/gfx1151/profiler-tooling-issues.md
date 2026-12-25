# gfx1151 Profiler Tooling Issues

This note tracks which profiler outputs are trustworthy enough to use while calibrating the gfx1151 emulator.

## What Works

- Counter discovery on gfx1151 is usable (477 PMCs on the local `~/rocm-systems/` stack):
  - `rocprofv3-avail list --pmc`
  - `rocprofv3-avail info --pmc`
  - `rocprofv3-avail pmc-check`
- Dispatch-windowed counters that are currently useful for this microbenchmark:
  - `SQ_WAVES_sum`, `Wavefronts`
  - `VALUInsts`, `SALUInsts`, `SQ_INSTS_FLAT`
  - `SQ_WAVE_CYCLES`, `SQ_BUSY_CYCLES`, `SQ_WAIT_CNT_VMVS`, `SQ_VMEM_BUS_STALL`
  - `L2CacheHit`, `GL2C_MISS_sum`, `FETCH_SIZE`
  - `TCP_REQ_sum`, `TCP_REQ_MISS`, `TCP_GL1_TCP_BACK_PRESSURE`, `TD_TC_STALL`, and windowable `TA_FLAT_TOTAL_CYCLES`
- `TCP`, `TD`, and `TA` per-WGP / per-CU indexing is now fixed on the local `~/rocm-systems/` stack (`aqlprofile` gfx11 WGP per-instance GRBM indexing and `Gfx115xFactory` `TA` block attributes `CounterBlockSaAttr | CounterBlockWgpAttr`):
  - `TA`, `TCP`, and `TD` all expose all 40 physical instances on gfx1151 (`DIMENSION_INSTANCE[0:1] DIMENSION_WGP[0:4] DIMENSION_SHADER_ARRAY[0:1] DIMENSION_SHADER_ENGINE[0:1]`).
  - Verified on `load_wmma_dualwave_scheduler --grid-x 64 --repeat-groups 256 --warmup 0 --iters 1`:
    - `0x33` (4 load waves on CU 0): `TCP_REQ_MISS` = `262656` (`inst0=262400, inst1=256`), `TCP_GL1_TCP_BACK_PRESSURE` = `4091/0`, `TD_TC_STALL` = `37118/256`, `TCP_REQ_sum` = `262656`, `TA_FLAT_TOTAL_CYCLES` = `66560` (exact: `64 * (4 * 256 + 8 * 2)`).
    - `0xcc` (4 load waves on CU 1): `TCP_REQ_MISS` = `262656` (`inst0=256, inst1=262400`), `TCP_GL1_TCP_BACK_PRESSURE` = `0/3627`, `TD_TC_STALL` = `247/36697`, `TCP_REQ_sum` = `262656`, `TA_FLAT_TOTAL_CYCLES` = `66560`.
    - `0xff` (8 load waves across CU 0 + CU 1): `TCP_REQ_MISS` = `524800` (`inst0=262400, inst1=262400`), `TCP_GL1_TCP_BACK_PRESSURE` = `20518/19488`, `TD_TC_STALL` = `39014/39938`, `TCP_REQ_sum` = `524800`, `TA_FLAT_TOTAL_CYCLES` = `132096` (exact: `64 * (8 * 256 + 8 * 2)`).
  - In non-windowed device counting (`rocprofiler_configure_device_counting_service`), `TA_TA_BUSY` reports all 40/40 TA instances across `0x33` (CU 0 dominant), `0xcc` (CU 1 dominant), `0xff` (50/50 split), and both 1-WG `mask33` and `mask37` runs (eliminating the earlier 4-of-40 TA blind spot where `mask37` read all zeros).
- Non-windowable TA metrics (`TA_TA_BUSY`, `MemUnitBusy`, `TA_ADDR_STALLED_BY_TC_CYCLES`, `TA_VMEMCMD_CYCLES`, `TA_VMEMREQ_CYCLES`) remain guarded correctly for dispatch counting:
  - Hardware perf windowing is unsupported for these events (`MemUnitBusy` depends on `TA_TA_BUSY`).
  - `rocprofv3` dispatch counting uses per-dispatch perf windows, so it warns and skips them instead of returning misleading sparse `0.0` values. Use device counting for those events, or use windowable `TA_FLAT_TOTAL_CYCLES` in dispatch mode.
- Multi-group PMC collection works in a single `rocprofv3` invocation by passing repeated `--pmc "..." --pmc "..." --pmc "..."` flags:
  - Default `--replay-mode application` runs one process per pass (`pass_1/`, `pass_2/`, ...).
  - Beta `--replay-mode kernel --kernel-replay-beta-enabled` replays each dispatch in-process into a single merged CSV. Exporting `ROCPROFILER_PC_SAMPLING_BETA_ENABLED` in the shell no longer blocks `--replay-mode kernel` or `--spm` when PC sampling is not actively requested via CLI flags or `ROCPROF_PC_SAMPLING_METHOD`.
- PC sampling (both `host_trap` and `stochastic`) is usable on gfx1151 in CSV and upstream RocPD SQLite output on the local `~/rocm-systems/` stack:
  - Supported configurations (confirmed via `rocprofv3-avail info --pc-sampling`):
    - `--pc-sampling-method host_trap --pc-sampling-unit time --pc-sampling-interval <>=1>` (e.g. `1024` us)
    - `--pc-sampling-method stochastic --pc-sampling-unit cycles --pc-sampling-interval <pow2 in 256..1048576>` (prefer `4096`-`65536`. `256` incurs high trap overhead, ring saturation, and pre-dispatch internal/blit samples with `dispatch_id=0`)
  - Upstream RocPD stores samples in `rocpd_gpu_pc_sample` (`wave_issued`, `inst_type`, `stall_reason`, `wave_count`, plus packed HW/arbiter state in `rocpd_blob_event` / `rocpd_info_blob_schema` / `rocpd_info_blob_field`). Stochastic databases register the dedicated `pc_sample_extdata_stochastic_gfx115` schema (including `arb_state_*_lds_direct`/`brmsg` and `sampling_lock_error`). On gfx1151, `wave_count` and arbiter state fields are always `0` because `SQ_PERF_SNAPSHOT_DATA1` does not exist in RDNA 3.5 hardware.
  - Undecodable in-range PCs (such as hardware sampling a wave retiring at `s_endpgm + 4` past `.text`) are handled safely under a synchronized instruction cache (emitting `"Decode unavailable for code object id <id> at offset <offset>"` in CSV instead of dereferencing a null decoded instruction. Verified 15/15 runs at `interval=4096` on `load_wmma_dualwave_scheduler`).
  - Pass `--complete-isa-decode` to populate `rocpd_disassembly_data` at collection time (otherwise the `rocpd` Python SDK decodes instructions lazily from `rocpd_info_code_object`).
  - Unsupported PC sampling configurations fail with a message pointing directly to `rocprofv3-avail info --pc-sampling`. Note that `rocprofv3-avail` prints singular `cycle`, while the `rocprofv3` CLI flag requires plural `--pc-sampling-unit cycles`.
- ATT detailed decode is usable when the selected target CU/SIMD catches a wave, and the 1 MiB KFD overflow is fixed on the local `~/rocm-systems/` stack:
  - validated command shape: `--load-wave-mask 0x33 --grid-x 64 --repeat-groups 1024 --warmup 0 --iters 1`
  - `--att-target-cu -1` auto-selects an active non-harvested target CU/WGP. `--att-no-intercept` works on gfx1151. `--att-triple-buffer` can complete small verified captures, but treat its output as suspect until packet/checksum validation passes.
  - 1 MiB double-buffered captures (`--att-buffer-size 1048576`) complete with `0` overflows (no more `790 KiB / ~250 us` buffer-full gaps) and emit full `stats_*.csv` decoded hit/latency/stall rows, including `global_load_b128` and `s_waitcnt vmcnt(0)`.
- ATT target misses are diagnosed instead of silently producing unusable output:
  - warning: `ATT decode produced no target CU/SIMD wave instruction records. Emitting zero-hit disassembly only. For instruction timing data, rerun with a larger workload or a different --att-target-cu/--att-simd-select.`
  - `stats_*.csv` and `code.json` contain zero-hit disassembly for the occupancy-reported kernel instead of old `code:null` / header-only output.
  - zero-hit rows confirm code-object mapping but are not instruction-timing data.

## Practical guidance

- Prefer dispatch-windowed `rocprofv3` counters (including `TCP_*`, `TD_*`, and windowable `TA_FLAT_TOTAL_CYCLES`) when per-dispatch totals are needed.
- Prefer `host_trap` or `stochastic` (`--pc-sampling-interval 4096`-`65536`) PC sampling over ATT if sampled-PC distributions are needed.
- Use ATT when per-instruction timeline/stall data is needed (`--att-target-cu -1` works on gfx1151, and 1 MiB captures no longer overflow). For tiny dispatches such as the original one-workgroup shape, increase the grid enough to occupy the selected target or sweep `--att-target-cu` / `--att-simd-select`.
- If ATT warns about no target CU/SIMD wave instruction records, the emitted zero-hit disassembly is not timing data. Rerun with a larger workload or a different target CU/SIMD.
- `--att-triple-buffer` has caused corrupted/misaligned trace output and checksum failures on gfx1151 ATT captures. Successful small captures do not prove reliability for longer or multi-dispatch runs. Prefer the default double-buffered ATT mode for calibration evidence. If triple buffering is required, validate per-dispatch packet checksums/record counts and cross-check hit counts and ordering against a double-buffered replay. Discard and rerun any capture with checksum or monotonic-timestamp anomalies.
- If source-line comments are needed from PC sampling, rebuild the benchmark with debug info first. The current `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh` uses `-O3` only and does not add `-g`.
- Some counter names from older docs still do not appear on this gfx1151 stack, e.g. `MemUnitStalled`, `FlatVMemInsts`, and `FetchSize`. Use `rocprofv3-avail` on this machine as the source of truth.
- For timing-model calibration on this microbenchmark, start with:
  - `SQ_INSTS_FLAT`
  - `SALUInsts`
  - `SQ_WAVE_CYCLES`
  - `SQ_BUSY_CYCLES`
  - `GL2C_MISS_sum`
  - `FETCH_SIZE`
  - `TCP_REQ_MISS`, `TCP_GL1_TCP_BACK_PRESSURE`, `TD_TC_STALL`, `TA_FLAT_TOTAL_CYCLES`
- Treat the missing mechanism as a wave-lifetime / backpressure effect, not as extra hidden memory traffic.
- Leading hypothesis for that mechanism: RDNA 3 and 3.5 return VMEM data in issue order across all waves that share the completion queue (AMD's Navi 4 deep dive and Chips and Cheese's wave X / wave Y experiment. RDNA 4 added out-of-order queues). A load wave's `s_waitcnt vmcnt` then waits behind earlier requests of the other load waves, and once more than about four waves have requests in the queue every wait grows with the slowest miss. Test it directly: one pointer-chasing wave and one wave of k independent L0-hit loads per iteration in the same work-group, placed with the placement masks on the same SIMD, the same CU, the other CU, and another WGP. The access ratio of the two waves gives the queue scope, and `SQ_WAIT_CNT_VMVS`, `SQ_VMEM_BUS_STALL`, `TCP_GL1_TCP_BACK_PRESSURE`, `TCP_PENDING_STALL_CYCLES`, `TD_TC_STALL`, and `TA_TA_BUSY` (via device counting) against the number of outstanding loads give the depth. (Note: `TA_ADDR_STALLED_BY_TC_CYCLES` and `TA_ADDRESSER_BUSY` stay `0` on flat/global `global_load_b128` traffic because they measure the TA texture addresser subblock. Use `TA_TA_BUSY`, `TA_FLAT_TOTAL_CYCLES`, `TA_VMEMCMD_CYCLES`, `TCP_GL1_TCP_BACK_PRESSURE`, and `TD_TC_STALL` for flat/global VMEM.)
- If non-windowed TA counters (`TA_TA_BUSY`, `TA_VMEMCMD_CYCLES`, `TA_VMEMREQ_CYCLES`) are collected via device counting (`rocprofiler_configure_device_counting_service`), sample while the GPU is actively running (e.g. during a multi-iteration loop). Sampling after the GPU returns to idle can read zeros once GFXOFF resets GC perf counters.
- Collection hygiene: rocprofv3 warns that `power_dpm_force_performance_level` is `auto`. Prefer the fixed-clock wrapper `amd/tests/deterministic/gfx1151/gpu_clock.sh` for repeatable runs. If using `profile_standard` directly, verify that the selected clock is safe before running a sustained workload. ATT traces the first dispatch of a kernel, which is cold (wavewait measured about 46k cycles cold against 39k warm for the same kernel on gfx1100). Use `--kernel-iteration-range` to trace a warm dispatch. Long traces can contain context-switch save/restore packets (`SQ_WAVES_SAVED`/`SQ_WAVES_RESTORED`). `s_delay_alu` is never traced and `s_clause` is sometimes traced as an IMMEDIATE packet, so a trace walk must skip instructions without packets.

## WMMA scheduler findings

- `rocprofv3 --att` needs a populated WGP, not just a populated GPU. A one-workgroup launch with `--att-target-cu 0` (or `--att-target-cu -1`) can miss the selected WGP entirely. Launching `--grid-x 20` and selecting `--att-target-cu 0 --att-simd-select 0` (or `--att-target-cu -1`) captured every WMMA scheduler kernel. This is expected target selection, not a decoder bug. The zero-hit warning, disassembly fallback, and 1 MiB KFD overflow fix are already in the local `~/rocm-systems/` stack.
- ATT is the only source that separated WMMA issue from execution: `duration - stall` is one cycle for a WMMA, while the 33-35 cycles are pipe latency and backpressure. Counter-only calibration would have kept the wrong 32-cycle occupancy model.
- Counter groups above a handful of PMCs still fail with `Error 38` (too many counters in one group) when placed in a single `--pmc` group. `rocprofv3` does not auto-split a single group. However, all three split groups can be collected in one `rocprofv3` invocation by passing repeated `--pmc "..." --pmc "..." --pmc "..."` flags:
  - Default `--replay-mode application` executes one process per pass (`pass_1/`, `pass_2/`, `pass_3/`).
  - Beta `--replay-mode kernel --kernel-replay-beta-enabled` replays each dispatch in-process into a single merged CSV. Caveat: later replay passes see warmed L0I/SQC caches (`SQC_ICACHE_HITS`/`SQC_ICACHE_MISSES` drop to `0` and `SQ_WAIT_IFETCH` drops relative to application replay).
- `--kernel-include-regex` sees the full launch set. `wmma_dualwave_scheduler` does not match `wmma_valu_scheduler_kernel`, `wmma_valu_chain_scheduler_kernel`, or `wmma_valu_novopd_scheduler_kernel`. Use `wmma_.*scheduler`. This is a filtering mistake, not a profiler issue, but it silently produces empty variant directories and should be documented in examples.
- The benchmark launches a warmup, the timed loop, and a verification dispatch. Each rocprofv3 invocation can therefore contain duplicate counter rows for the same kernel. Deduplicate or profile a one-dispatch wrapper before comparing. The current comparison script treats repeated rows as repeat samples only after checking that they are actually separate runs.
- Fixed-clock runs print `performance_level='manual'`. Counters still collect. The warning is about clock policy, not counter validity. Restore `auto` after the run.
- `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, `SQ_WAVES`, `SQC_ICACHE_HITS`, and `SQC_ICACHE_MISSES` were deterministic (`min == max`) over ten fixed-clock runs, and `SQ_WAIT_DELAY_ALU`, `SQ_WAIT_INST_VALU`, and `SQ_WAIT_INST_ANY` also had zero spread across all one-wave-per-SIMD (`wg-x=128`) cases and `valu-512` (with <=0.2% dispatch-phase spread in the other four-wave cases). Subtracting two repeat counts (`repeat=1024` minus `repeat=256`) removes prologue `s_load` jitter from cycle and wait slopes.
- `SQ_WAIT_ANY` (`ATT Idle`, including `SQ_WAIT_DELAY_ALU`, `SQ_WAIT_IFETCH`, and `SQ_WAIT_CNT_LGKM`) and `SQ_WAIT_INST_ANY` (`ATT Stall`, including `SQ_WAIT_INST_VALU`) are disjoint pre-issue versus post-selection wait buckets (`SQ_WAVE_CYCLES = Active + SQ_WAIT_ANY + SQ_WAIT_INST_ANY`). At one wave per SIMD, `SQ_WAIT_INST_VALU` per wave-iteration matches summed ATT `stall` to within 0.5 cycles.
- PC sampling CLI and method support: gfx1151 supports both `--pc-sampling-method host_trap --pc-sampling-unit time` (interval `>= 1` us) and `--pc-sampling-method stochastic --pc-sampling-unit cycles` (power-of-two `256..1048576`). The CLI accepts plural `cycles` (not singular `cycle` as printed by `rocprofv3-avail`), and unsupported configurations direct users to `rocprofv3-avail info --pc-sampling`.

## Load findings

- `mask17` and `mask33` stay in the fast `4`-load regime.
- Default `load-wave-count=5` and `mask37` stay in the slow `>4`-load regime.
- From `mask33` to `mask37` on hardware:
  - `SQ_INSTS_FLAT`, `SALUInsts`, `VALUInsts`, `GL2C_MISS_sum`, and `FETCH_SIZE` scale by about `1.25x`
  - `SQ_WAVE_CYCLES` and `SQ_BUSY_CYCLES` scale by about `1.56x` relative to that work increase
- Interpretation:
  - the slow regime is not explained by occupancy changes or hidden extra fetch traffic
  - the dominant missing mechanism is that waves stay alive much longer once active load waves exceed `4`
  - same-SIMD pair placement matters much less than the `>4` active-load-wave threshold

## Remaining constraints

### ATT targeting tiny dispatches remains a sampling limitation

- The original one-workgroup `mask33` shape can still miss the selected detailed ATT target CU/SIMD (even with `--att-target-cu -1`, which picks a static non-harvested WGP). Current tooling makes this obvious and emits zero-hit disassembly, but instruction timing still requires a target that actually sees a wave.
- If exact one-workgroup tracing is required, sweep target CU/SIMD and keep the run isolated. A sequential sweep found `--att-target-cu 0 --att-simd-select 0x0` can capture this shape, but repeated runs can still miss because the dispatch is very small.

### Hardware & replay caveats

- Non-windowable TA metrics (`TA_TA_BUSY`, `MemUnitBusy`, `TA_VMEMCMD_CYCLES`, `TA_VMEMREQ_CYCLES`) cannot be collected in dispatch-windowed `rocprofv3` mode and require device counting while the GPU is active (before idle GFXOFF resets GC counters).
- Kernel replay (`--replay-mode kernel --kernel-replay-beta-enabled`) warms L0I/SQC caches across passes within a dispatch, so cold-cache L0I/ifetch measurements should continue using `--replay-mode application`.
- `--att-triple-buffer` output can fail checksum/consistency validation or emit malformed triples on gfx1151. It is not a drop-in replacement for default double buffering. Validate checksums and compare counters against a default-mode capture before using it as evidence. In the issue-scale closure round, a single-dispatch `smem_burst4 0xff` double-buffered capture aborted during profiler shutdown after writing only zero-hit disassembly. Rerun target selection or use a larger grid and verify packet completion before treating a capture as timing evidence.
- `SQ_PERF_SNAPSHOT_DATA1` does not exist on RDNA 3.5 hardware, so stochastic PC sampling reports `wave_count = 0` and zeroed arbiter issue/stall state bits on gfx1151.
