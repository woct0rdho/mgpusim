# Issue-Scale and Front-End Control Microkernel

## Status

Refinement round complete. The unified default `-gpu gfx1151` model passes the fresh WMMA 54-cell gate and the fresh load-use Study 1-4 gate, and implements hardware-backed issue/front-end mechanisms without benchmark-specific switches. The issue-scale comparator still reports 41 failing checks (Studies 1, 2, and 4). They are real residuals, not suppressed: Study 3 `s_waitcnt_depctr` now matches within `1` cycle (all cells exact), and the remaining failures are documented with measured data and proposed mechanisms below. Do not advance to `lds-fragment-probe.md` until these gates pass or are explicitly waived.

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

All changes are in the unified default `-gpu gfx1151` path. Shared builders remain architecture-neutral:
- Scheduler/branch timing (`amd/timing/cu/scheduler.go`, `branchunit.go`, `cubuilder.go`, `comp.go`): `SCCToBranchCycles = 9` is now armed only for instructions that write SCC (`writesSCC`), not `s_mov_b32`/`s_getreg_b32` fillers. Branch unit pipeline is `3` cycles. RDNA 3.5 taken redirects use a `7`-cycle pre-issue bubble (`5` observed fetch-wait cycles). The keep-buffered path sets `BranchRedirectNotBefore` and `FetchWaitNotBefore` for correct IFETCH attribution. Per-`StageState.BranchTaken` removes the global cross-unit race while preserving the legacy checkpoint field.
- VALU/scoreboard (`valu_timing.go`, `scoreboard.go`, `issuearbiter.go`, `scheduler.go`): ordinary VALU result/RAW latency remains `5` (`saluResultLatency = 2`). A VALU burst (write quota, VGPR-only RAW bypass) may issue ahead after scalar/branch issue and resets on other non-VALU issues. this reproduces the measured `VALU_a1..a5` slopes within `3.5%`. VALU writes to VCC set `VCCBusy = 17`. Scalar reads with an SGPR dependency after VALU wait `8` cycles. VALU instructions reading an SGPR arm `VALUToScalarNotBefore = 7`. `s_getreg_b32` after a VALU issue waits `17` cycles. The per-unit arbiter uses a priority-aware sticky owner, preserving clause locks. VOPD uses the same `5`-cycle result latency.
- `s_waitcnt_depctr` (`scheduler_timing.go`): per-field deadlines `va_vdst = 12`, `depCtrWaitDrainCycles = 1`, `va_sdst = 18`, `va_vcc = 16`, `sa_sdst = 7`, `va_ssrc = 7`.
- Sleep/wakeup (`scheduler.go`): `s_sleep N` aligns to the free-running modulo-64 tick counter.
- Front end (`instfetch.go`, `state.go`, `comp.go`, gfx1151 builder): removed fake per-wave `InstCacheTags`, `InstCacheMissCycles`, `l0iLineMiss`, and `PrevInstLines`. Retained real `L1ICache -> L2Cache`. Added shared per-SIMD front buffer (`FrontBuffers`, 32 x 128 B LRU lines). Synchronous front-buffer hit appends data and sets a `4`-cycle hold only when no ready instruction exists. Serial per-wave fetch is limited to the current `FetchEpoch` (stale-epoch requests do not block the new stream). Fetch resyncs on empty buffers/reset redirect. `InstBufByteSize = 4 x 128 B`.
- Builder latencies: gfx1151 `L1I`/`L1S` bank latency `6` (via new `WithL1SBankLatency`. Shared shader-array default restored to `1`), `L2Cache.BankLatency = 72`, `idealmemcontroller.Latency = 217`, `VMemResultLatency = 6` (reduced from `8`. Load-use gates still pass).
- Tracker/metrics (`wavefrontstatetracker.go`): fetch wait uses `FetchWaitNotBefore` when set. VALU-to-scalar and non-WMMA scoreboard hazards are reported as `stage1_wait` (pre-selection `SQ_WAIT_ANY`), matching hardware's `SQ_WAIT_INST_ANY = 0` on ratio kernels.
- WMMA deterministic count (`scheduler.go`): skipped dependency-encoded `s_delay_alu` starts/ends a zero-time Special task so `SQ_INSTS_ALL` delta matches hardware.

## Validation results

- `go build ./...`, `go test -count=1 ./...`, and `golangci-lint run ./... --timeout=10m` pass.
- WMMA 54-cell: `compare_pmc.py` exits `0`. MAPE `1.25%` busy / `0.89%` wave. All deterministic instruction/wave deltas exact.
- Load-use: all gated baseline and Study 1-4 cells pass (`compare_load_use.py` exits `0`). Warm-MALL 9-cell worst `-2.40%`. Study 1 wait `68` vs `70.9-71.2` hardware with zero steady-state misses. Study 2 waits within `7` cycles. Study 3 worst `+6.23%`. Study 4 worst `+4.74%` total / `+3.23%` wait.
- Issue-scale (`compare_issue_scale.py`, 347 fresh model cases): 41 failing checks, rest pass:
  - Study 1a: `salu_indep-0xff -5.53%`, `salu_dep-0xff +5.74%`.
  - Study 1d: `smem_latency-0xff -5.68%`. `smem_burst4-{0x01,0x03,0x05,0x0f,0xff} +5.3%..+8.2%`.
  - Study 2a/b: `clause_l8-0x11 +11.8%`, `prio_valu-0x11 -6.57%`.
  - Study 2c: `wakeup-0x11 +29.0%`, `wakeup-0x03 +19.0%`, `wakeup-0x05 +19.1%`.
  - Study 3: all `s_waitcnt_depctr` cells pass within `1` cycle (`sa_sdst` exact).
  - Study 4 cycles: small `0xff` `fp128` `-10.1%..-10.7%`, `fp192` `-5.4%..-6.5%`, `fp256-pf3-0xff -3.5%`. `fp65536` `-4.7%..-7.7%` (both masks). `fp2048`/`fp4096` cycles pass within `0.2%`.
  - Study 4 fetch/hits: `0xff` `fp2048` fetch `40` vs `37.9` (abs gate `1.5`), `fp4096` `120` vs `104.4` (`+15.6`), `fp4096` `0x01` prefetch `21.0` vs `17.5-19.7` absolute/relative failures. Small-loop prefetch edge cells (`fp256-pf1/pf3-0xff`, `fp320-pf2`, `fp384-pf2/pf3+`) exceed the `1.5`-cycle absolute gate. `fp65536` fetch `33.5k` vs `31.9k` (`0x01`) and `209.5k` vs `156.5-162.9k` (`0xff`), misses `497` vs `515`, and model hit counts differ (`17` vs `1`, `136` vs `4`).
  - Larger footprints `fp2560/3072/3584/8192` and masks `0x11/0x03` from `hw-timer-new`/`hw-pmc-new` are measured hardware data but not yet wired into the comparator gates.

## Remaining limits and proposed mechanisms

- Study 1 same-SIMD SALU/SMEM contention: `salu_indep/dep` at `0xff` bracket hardware with a sticky owner (`70`/`132` model vs `74.1`/`124.8` hardware), showing the arbiter is too serial on independent SALU and too serial on dependent chains. `smem_burst4` is uniformly low across masks while `smem_latency 0xff` is high. This points to missing scalar-memory issue overlap/queueing rather than a single constant. Proposed: capture target-SIMD ATT for `salu_*` and `smem_*` at `0xff` and model the actual scalar issue arbitration and L0S transaction overlap. Do not tune per-mask offsets.
- Study 2 clause/priority/wakeup: `clause_l8-0x11` and `prio_valu-0x11` fail while `clause_off/l4/l16/l32` pass, indicating the clause lock duration/owner-switch boundary is still slightly wrong. `wakeup-0x03/0x05` and `0x11` fail because the wakeup wave shares the front end with the sleeping wave and cold-fetches serially. An earlier attempt to allow parallel epoch-0 block fetches fixed wakeup but caused stale-request/redirect deadlock (fixed for current-epoch filtering, then disabled for safety). Proposed: model independent per-wave fetch transactions identified by `(WF, FetchEpoch)` with redirect cancellation, then re-test cold contention. Add ATT arbitration traces for the two-wave priority/clause cases.
- Study 4 small-loop `0xff` and fetch attribution: `fp128/fp192` `0xff` issue-limited model cycles (`58`/`90`) are faster than hardware (`64.5`/`96`) because the two waves' branch/tail phases overlap perfectly. Hardware adds `~6.5`/`6` idle cycles per iteration. `fp2048/4096` cycle slopes already match within `0.2%`, but `0xff` fetch wait is over-counted (`+2.1`/`+15.6` cycles) because the model does not reproduce lockstep sharing of front-buffer/L1I misses across two waves on the same SIMD. `fp65536` model misses `497` vs `515`, duplicate interleaving differs (`hit` counts `17/136` vs `1/4`), fetch slope is high, and cycles are `5-8%` low.
  - Proposed: add per-SIMD line/MSHR coalescing visibility to the front buffer, count front-buffer vs L1I hits with hardware semantics, and model the lockstep branch/tail barrier for two-wave loops. Prefetch-distance effects on small loops need an explicit prefetch model (hardware `pf` behavior is non-monotonic and currently unmodeled).
- Hardware gaps: `fp8192` `0x11/0xff` at `n256` overflows the 20-bit shader timer. Collect `n128` (or modulo-delta `n64/n192`) before adding those cells to gates. `hw-pmc-new` covers duplicate miss counters for `4096/65536` but not every new footprint/mask. Complete the sweep before widening the comparator.

## Exit gate

- `placement_probe`, fresh WMMA 54-cell (`compare_pmc.py` exits `0`), and fresh load-use (`compare_load_use.py` exits `0`) pass.
- No cross-architecture parameter leak in shared builders: `shaderarray/builder.go` default L1S bank latency is `1`, gfx1151 sets `6` through `WithL1SBankLatency(6)`.
- Deterministic WMMA instruction deltas remain exact.
- Study 3 `s_waitcnt_depctr` passes within `1` cycle.
- Issue-scale Studies 1, 2, and 4 still have the 41 failures listed above. `issue-scale-probe.md` is therefore not yet fully closed and `lds-fragment-probe.md` should wait for those residuals or an explicit waiver.
