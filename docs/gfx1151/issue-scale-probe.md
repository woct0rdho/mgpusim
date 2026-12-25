# Issue-Scale and Front-End Control Microkernel

## Status

Refinement round 1 and the Closure round (Round 2) are implemented. Studies 1, 2, and 3 pass every gated cell, Study 4 passes all cycle, refill-miss, and small-loop cells after repeated PMC medians, and the `fp2560..8192`/`0x11`/`0x03` cells plus warmed `wakeup` slope comparison are wired into `compare_issue_scale.py`. Four Study 4 `SQ_WAIT_IFETCH` checks remain open (two narrowly at the `1.5`-cycle absolute limit, and the frontbuffer-resident `fp4096 0xff` / `fp8192 0x11` paired-wave attribution cells). WMMA 54-cell has three small residuals (`ratio-k8-vopd-512` busy `+3.62%` vs `3.5%`, and two `k{24,32}-vopd-512` fetch-wait cells `~2.0` cycles low). Load-use (`compare_load_use.py`) exits `0`. The exit gate is therefore not fully closed. Do not advance to `lds-fragment-probe.md` without a waiver or fixing the documented residuals.

## Purpose

A logical timing CU in MGPUSim represents one gfx1151 WGP (four SIMD32 units across two physical CUs: `CU 0 = SIMD 0 + SIMD 2`, `CU 1 = SIMD 1 + SIMD 3`, wave allocation order `0, 2, 1, 3`). With register-only WMMA/VALU/VOPD and single-WGP VMEM/L0V calibrated, this probe isolates:
- Per-SIMD/WGP SALU, Branch, and L0S SMEM scaling, VALU latency/RAW behavior, `s_getreg_b32`, `s_delay_alu`, and taken/not-taken branch + `SCC -> branch` timing.
- Intra-SIMD scheduler arbitration under `s_clause`, `s_setprio`, and `s_sleep` / `s_wakeup`.
- `s_waitcnt_depctr` producer latencies vs. wait-drain overhead (`va_sdst`, `va_vcc`, `sa_sdst`, `va_ssrc`, `va_vdst`, combined).
- Shared per-SIMD L0I/front-buffer capacity, prefetch distance, and L1I -> L2 refill/coalescing latency.

## Location and artifacts

- Kernel/hardware harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/hip/issue_scale_probe.hip.cpp`, `build.sh`
- Simulator/functional harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/main.go`
- Hardware PMC, timer, ATT, model artifacts, and comparator: `~/tmp/mgpusim/issue-scale-validation/` (`compare_issue_scale.py`)
- Refinement artifacts: `~/tmp/mgpusim/issue-scale-refinement/` (hardware timer logs `hw-timer-new/`, targeted PMC logs `hw-pmc-new/`, REQ logs `hw-req/`, model binaries)
- Regression gates: `~/tmp/mgpusim/wmma-dualwave-validation/compare_pmc.py`, `~/tmp/mgpusim/load-use-validation/compare_load_use.py`
- Unit tests: `amd/timing/cu/issue_scale_test.go`, `amd/insts/disassembler_test.go`, `amd/emu/gcn3/alusopk_test.go`

## Measured hardware findings (1500 MHz idle GPU)

All measurements used an idle GPU at fixed 1500 MHz SCLK and repeat slopes (`M(1024) - M(256)` unless noted). Runs were sequential.

### Study 1 - SALU, branch, `s_getreg_b32`, `s_delay_alu`, L0S SMEM

- Per-SIMD SALU & Branch: `salu_indep` (`53.0`), `salu_dep` (`84.0`), `cmp_branch_f0` (`21.0`), `branch_nottaken` (`45.0`), and `smem_latency` (`483.0`) are identical across `0x01`, `0x03` (same CU), `0x05` (opposite CU), and `0x0f` (4 waves, 1/SIMD). Contention appears at `0xff` (2 waves/SIMD). RDNA 3.5 executes SALU and branches per SIMD (`ScalarUnitCount = 4`, 4 `BranchUnits`).
- SALU issue & dependency latency: 32 independent `s_add_u32` ops take `53.0 - 21.0 = 32.0` cycles (`1.0`/op). 32 dependent `s_add_u32` ops take `84.0 - 20.0 = 64.0` cycles (`saluResultLatency = 2`).
- Branch timing: `branch_nottaken` (`45.0`) minus `cmp_branch_f0` (`21.0`) across 8 `s_cbranch_execz` gives not-taken branch = `3.0` cycles. `cmp_branch_f0..f8 = 21, 22, 23, 25, 29` proves `SCC -> branch` is `<= 2` cycles, while taken-branch execution + redirect is `~18` cycles, including `~5.0` `SQ_WAIT_IFETCH`.
- `s_getreg_b32`: `getreg_b2b` (4 consecutive) = `48.0` cycles (`~8` cycles spacing, matching the `8.0`-cycle timer floor). `getreg_f0/f4/f8/f16 = 25, 30, 34, 42`.
- `s_delay_alu`: `valu_only` (16 ops, 4 accumulators) = `37.0`. `valu_delay8` (+8 non-stalling `s_delay_alu`) = `44.0` (`~1` issue cycle per serialized `s_delay_alu`).
- L0S SMEM: `8 KiB` `s_load_b128` ring hits 16 KiB L0S. `smem_latency = 483.0` for 16 serial loads (`~30` cyc/load, `~25` cyc `lgkmcnt` wait). `smem_burst4 = 159.0` (`~10` cyc/load). `0xff` `smem_latency = 513.0`, `smem_burst4 = 169.9`.
- Refinement VALU accumulator sweep (`1..5` accumulators, with/without explicit `s_delay_alu`) confirmed the model's `5`-cycle ordinary VALU result/RAW timing and burst behavior. Modeled slopes are within `3.5%`.

### Study 2 - `s_clause`, `s_setprio`, `s_sleep` / `s_wakeup`

- `s_sleep N` (`0x01`): `sleep_0/1/2/4/8 = 22.0 / 64.0 / 128.0 / 256.0 / 512.0` cycles. Exact multiples of `64` prove hardware sleeps until `N` ticks of a free-running 64-cycle counter (`nextTick = ((nowCycle / 64) + N) * 64`), not `42 + 64*(N-1)`.
- `s_wakeup`: wakes sleeping waves early across `0x11`, `0x03`, and `0x05` (`~1858` cycles total).
- `s_clause` (`0x03` vs `0x11`): `0x03` (different SIMDs) = `55 / 61 / 57 / 56 / 56 / 56` for `off / l4 / l8 / l16 / l32 / l16_b4` (with `SQ_WAIT_INST_VALU = 2.0/wave` at `off`). On `0x11` (same SIMD), all clause lengths stay near `76-79` cycles (`77.9 / 79.0 / 76.0 / 78.0 / 78.0 / 75.8`).
- `s_setprio` (`0x11`): `prio_salu`: wave 0 (`prio 3`) runs at solo speed `53.0` cyc/iter. Wave 4 (`prio 0`) `79.6` (`ratio 1.50`, `avg 66.25`). `prio_valu`: wave 0 `58.5`, wave 4 `86.1` (`ratio 1.47`, `avg 72.25`, `BUSY 86.7`).

### Study 3 - `s_waitcnt_depctr`

Round 1 slopes:
- `va_sdst f0..f8`: `41, 41, 41, 41, 41`.
- `va_vcc f0..f8`: `39, 39, 39, 39, 39`.
- `sa_sdst f0..f8`: `36, 36, 36, 36, 39` (`+3` knee at `f8`).
- `va_ssrc f0..f8`: `30, 30, 30, 30, 33` (`+3` knee at `f8`).
- `combined f0 / f4`: `44 / 44`.

The model now uses separate producer deadlines and a `1`-cycle drain. All Study 3 comparator cells are within `1` cycle and the `sa_sdst` set is exact (`36, 36, 36, 36, 39`).

### Study 4 - Shared front buffer, prefetch distance, and refill

Round 1 findings:
- `128 B .. 2 KiB` (`0x01`): `SQ_WAIT_IFETCH = 4.3-5.3` cycles/iter, `SQC_ICACHE_HITS = 0`, `MISSES = 0` for `pf = 0..3`. At `0xff`, `fp128` is `64.5` cycles/wave (`58` VALUs + `6.5` overhead).
- `4 KiB`: `0x01` jumps to `SQ_WAIT_IFETCH = 20.0` (`17.5` at `pf=3`), `SQC_ICACHE_HITS = 20.0` (`MISSES = 0`). `0xff` has `SQC_ICACHE_HITS = 78.8` and `SQ_WAIT_IFETCH = 104.4` (`13.0`/wave).
- `64 KiB`: `SQC_ICACHE_MISSES = 515` (`65536/128 = 512` lines, 128 B L0I line) on both `0x01` and `0xff` (WGP-shared MSHR coalescing). `0x01` `SQ_WAIT_IFETCH = 31.9k` (`~62` cycles/missed line), `SQ_WAVE_CYCLES = 49.0k`. `0xff` `SQ_WAIT_IFETCH = 157k` (`19.6k`/wave), `SQ_WAVE_CYCLES/wave = 50.2k`.

Refinement hardware data (`hw-timer-new/`, `hw-pmc-new/`, `hw-req/`):
- Footprint timer slopes (`pf=0`, repeats 64/256, 1500 MHz): `fp2048 = 530`, `2560 = 658`, `3072 = 786`, `3584 = 914`, `4096 = 1057`, `8192 = 2081` cycles per active wave for `0x01`/`0x03` (doubled for `0x11`/`0xff`). `fp8192` `0x11`/`0xff` `n256` timer counter overflows (sentinel, use `n128`). These slopes pin a shared per-SIMD front buffer capacity cliff near `4 KiB`.
- At `fp4096`: `0x01` `SQC_ICACHE_HITS = 20.0`. `0x11` total `~20`. `0x03` total `40`. The `0x11` vs `0x03` distinction proves the buffer is shared per SIMD (not per wave and not per CU).
- `fp65536`: `SQC_ICACHE_REQ1028 ≈ 2 x 512` 64 B blocks per 128 B line. `0x01` misses `515`, `SQC_ICACHE_MISSES_DUPLICATE = 512`. `0xff` misses `515`, duplicates `3593` (L1I hit duplicates quantify shared MSHR coalescing).
- Prefetch distance (`pf=0..3`) changes small-loop fetch wait non-monotonically on hardware (`fp256 pf1 7.22` vs `pf2 4.61`, `fp320 pf2 2.48` vs `pf0 4.90`, `fp384 pf2 2.97` vs `pf3 6.81`), a residual not yet modeled.

## Implemented model changes

All changes stay in the unified default `-gpu gfx1151` path. Shared builders remain architecture-neutral where not noted:
- Scheduler/branch timing (`scheduler.go`, `branchunit.go`, `issuearbiter.go`): `SCCToBranchCycles = 9` is armed for any scalar ALU instruction (including `s_mov_b32` fillers), which fixes `cmp_branch_f0..f8 = 21,22,23,25,29`. Branch pipeline `3` cycles. RDNA 3.5 taken redirect `7` cycles with `5` observed fetch-wait cycles. `HasWMMA` waves use the waited-oldest eligibility rule while WMMA programs execute, preserving the 54-cell WMMA scheduler gate. Ordinary waves use the next item.
- VALU FIFO and arbitration (`simdunit.go`, `valu_timing.go`, `scoreboard.go`, `issuearbiter.go`, `state.go`): removed `VALUBurstWrites`/`PrimeVALUBurst`/`VALUCanBypassRAW`/`valuEarlyIssueAllowed`, the hardcoded `17`-cycle `s_getreg_b32` VALU rule, and sticky `UnitOwner`. Ordinary VALU/VOPD instructions enter a per-SIMD 5-entry post-issue FIFO with 5-cycle result readiness. `s_getreg_b32` drains the wave's FIFO. `WaveAge` is the 4-bit priority field advanced on a two-cycle clock while selected (32-cycle dominance burst). After each 32-wrap fairness epoch the two slot quadrants exchange age bands so SIMD pairs do not keep a permanent issue bias. `s_clause` handover is immediate through per-unit priority selection.
- Scalar SMEM (`scalarunit.go`, `state.go`, `computeunit.go`): `runFastRDNA35` retires SMEM from Read in the issuing cycle (1 issue cycle per `s_load_b128`). When a peer wave shares the SIMD, request admission is held for the measured two-cycle `lgkmcnt` wait growth (`26 -> 28` cycles in the `smem_latency_0xff` ATT capture). gfx1151 sets `WithL1SBankLatency(7)` and `ScalarUnitCount = 4`.
- Front end (`instfetch.go`, `state.go`, `comp.go`, `shaderarray/builder.go`, gfx1151 builder): 64 B fetch blocks with a `4 x 64 B` (256 B) wave instruction buffer. `S_SET_INST_PREFETCH_DISTANCE` partitions the buffer (`pf=1` keeps 2 blocks behind, `pf=2` keeps 1, `pf=3` keeps 0). Per-SIMD 32x128 B LRU front buffer with in-flight line coalescing across waves on the same SIMD (same-wave second-block requests remain duplicate L1I requests). Redirect/fetch epochs persist through `PendingInstBlocks`. Per-SIMD fetch ports replace the single per-CU throttle. L1I uses `SetMappingModulo` with line stride 1 (removing the hash-index surviving-hit spike: model `fp65536` misses `514`, hits `0` vs hardware `515`, hits `1`. Duplicate requests `512`/`3590` vs hardware `512`/`3593`). Demand lookahead is capped to one block so deeper `pf` does not overlap serialized L2 line fills on `fp65536`.
- Latencies (`gfx1151/builder.go`): `VMemResultLatency = 0`, `WithL1VBankLatency(41)`, `WithL1IBankLatency(6)`, `WithL1SBankLatency(7)`, L1I modulo set indexing, `L2Cache.BankLatency = 50`, `idealmemcontroller.Latency = 239`.
- Tracker/metrics: VALU-to-scalar and non-WMMA scoreboard hazards remain `stage1_wait`. Fetch wait uses `FetchWaitNotBefore`. Pending/decode states are tracked separately.

## Validation results

- `go build ./...`, `go test -count=1 ./...`, `go test ./internal/architecture`, and `golangci-lint run ./... --timeout=10m` pass.
- Load-use: `compare_load_use.py` exits `0`. Final model: L0V wait `71.0` vs hardware `71.0`, warm-MALL `367` vs `367`, Study 1 `0x03 ring=64` spill wait `125` vs `133` (residency/spill classification exact. Residual `-6%`), Study 2 ring=64 waits within `11` cycles (hardware `71/40/20/8`, model `70/51/31/11`), baseline/Study 3/Study 4 gates pass.
- WMMA: fresh `compare_pmc.py` has 54-cell MAPE `1.22%` busy / `1.07%` wave. All deterministic deltas, `dICache`, wait-sum gates, and 51/54 cells pass. Open checks: `ratio-k8-vopd-512` `SQ_BUSY_CYCLES +3.62%` (gate `3.5%`), `ratio-k24-vopd-512` fetch `3.3` vs `5.4`, `ratio-k32-vopd-512` fetch `3.3` vs `5.3` (fetch gate `1.5` cycles/wave).
- Issue-scale fresh comparator (`452` fresh model cases, repeated hardware PMC medians for jittery cells): Studies 1, 2, 3 pass all cells. Study 4 all cycle slopes pass (`fp128..fp8192`, all `pf`, masks `0x01/0x11/0x03/0xff`. Largest cycle deviation `-3.6%`), `fp65536` passes refill/cycle gates against PMC `SQ_WAVE_CYCLES`. Four fetch-wait checks remain:
  - `fp3072 pf0 0x11`: `10.0` vs `11.54` (`-1.54`, absolute gate `1.5`. Repeated hardware slopes `10.08/11.79/11.50`).
  - `fp4096 pf0 0x11`: `23.43` vs `25.15` (`-1.72`. Repeated hardware `25.71/26.42/24.29`).
  - `fp4096 pf0 0xff`: `93.95` vs `103.90` (`-9.6%`, model `L1ICache` hits `152.3` vs hardware `78.9`. Repeated hardware `102.77/109.28/102.98`).
  - `fp8192 pf0 0x11`: `27.67` vs `25.63` (`+2.04`. Repeated hardware `25.62/25.63/24.68`).
- Wakeup apples-to-apples: hardware `--warmup 0` and `--warmup 3` give the same `wave0` p32 timer (`1849.0`), `p128` (`7129`), slope `55.0` cycles/iter, cold/warm fixed offset `~89` cycles. Model slope is `54.0` (`-1.8%` to `-1.9%` across `0x03/0x05/0x11`), fixed offset `~596` cycles (simulator dispatch rotates shader arrays and starts with cold code fetch. Offset-adjusted p32 `~1816` vs `1849`, `-1.8%`). The comparator gates the slope and reports the offset-adjusted p32 value. Both warm runs and the cold-dispatch offset are recorded.
- Hardware `fp65536` timer vs PMC: `HW_REG_SHADER_CYCLES` slope is `52.9-54.5k` while PMC `SQ_WAVE_CYCLES` is `48.5-50.3k` per wave (`~8-9%` higher across `pf=0..3`). The model timer (`48.7-49.3k`) tracks the PMC counter. The comparator gates `fp65536` cycles against per-wave PMC `SQ_WAVE_CYCLES` and prints the timer slope.

## Hardware measurement notes and remaining residuals

- Idle-GPU hygiene (`gpu_busy_percent <= 2`, idle `pp_dpm_sclk`, no `/dev/kfd` clients) and fixed 1500 MHz via `gpu_clock.sh` were used for every hardware run. Missing `fp8192 pf1/pf3 0x11/0xff n128` timer logs were collected. `hw-pmc-repeat/` contains three repeated runs for low-counter jitter cells: e.g. `fp256 pf1 0x01` `[4.94,4.99,5.29]` (old `7.22`), `fp320 pf2 0x01` `[5.22,5.35,5.23]` (old `2.48`), `fp384 pf2/pf3` `[5.02,4.65,5.04]`/`[5.02,5.0,6.91]`, `fp2048 pf0 0xff` `[40.13,40.43,40.63]` (old `37.90`). `fp2560 pf0 0x11` is highly jittery (`[5.35,22.73,11.69,10.1]`), and `fp3584` fetch-wait counters range `2.7-14.6` across runs. The comparator uses pooled repeated medians for these low counters.
- Per-SIMD paired-wave fetch attribution remains the open mechanism: the model reproduces total refill misses (`514` vs `515`), duplicate requests (`512` vs `512`, `3590` vs `3593`), and `fp65536` single/quad fetch waits, but under-counts pair fetch wait on the `4 KiB` front-buffer cliff (`fp4096`) while over-counting `fp8192 0x11`. Hardware ATT `smem` captures (`smem_latency_01`, `smem_latency_ff`, `smem_burst4_01`) confirm the `lgkmcnt` wait `26 -> 28` growth used by the scalar peer-wave hold. The `smem_burst4_ff` capture aborted during profiler shutdown (zero-hit disassembly only).
- `profiler-tooling-issues.md` records the triple-buffer ATT corruption/checksum caveat. The closure captures used default double buffering and 1 MiB buffers.
