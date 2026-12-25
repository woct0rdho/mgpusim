# Issue-Scale and Front-End Control Microkernel Plan

## Status

Active next Phase 1 probe (after `load-use-delay-probe.md` closure).

## Purpose

A logical timing CU in MGPUSim represents one gfx1151 WGP (four SIMD32 units across two physical CUs: `CU 0 = SIMD 0 + SIMD 2` and `CU 1 = SIMD 1 + SIMD 3`. Wave allocation order `0, 2, 1, 3`). With register-only WMMA/VALU/VOPD (`wmma-dualwave-scheduler.md`) and single-WGP VMEM/L0V (`load-use-delay-probe.md`) closed, four front-end and scheduler mechanisms remain uncalibrated and are prerequisites for LDS (`lds-fragment-probe.md`), combined staging (`load-wmma-dualwave-scheduler.md`), GEMM, and FlashAttention:
- two-CU-per-WGP partitioning and 1-cycle pipelined wave issue of `ScalarUnit`, `BranchUnit`, and SMEM (`0x03` same-CU vs `0x05` opposite-CU, `-mcumode` vs WGP mode), plus true zero-cycle `s_delay_alu` execution, `s_getreg_b32` read latency, and direct PMC `s_cmp -> s_cbranch_scc` calibration (closing both the `-12%` Study 1 `s_getreg_b32` underprediction and the `+8.5%` Study 2 `ring=64` legacy 3-cycle `ScalarUnit` + 1-cycle `s_delay_alu` overprediction in `load-use-delay-probe.md`)
- scheduler arbitration under `s_clause` (`2..63` VALU/SMEM clauses and `BREAK_SPAN`), `s_setprio` (`0..3`), and `s_sleep` / `s_wakeup`
- `s_waitcnt_depctr` forwarding latencies on `va_sdst`, `va_vcc`, `sa_sdst`, and `va_ssrc` (`v_readfirstlane_b32`, `v_cmp`, and VALU/SALU SGPR hazards)
- multi-line sequential L0I instruction prefetch and sliding look-ahead/look-behind window (`s_set_inst_prefetch_distance` `1..3`) plus L0I->GL2 refill latency on loops exceeding the per-wave instruction buffer and the 32 KiB L0I

This microkernel isolates those four mechanisms without VMEM or LDS traffic.

## Hardware & Codebase Reference

Key RDNA 3.5 ISA (`~/rdna35-isa-markdown/rdna35_instruction_set_architecture.md`) and current MGPUSim codebase facts to build from directly:
- Wave placement inside one WGP (`grid-x = 1`, `block-x = 256`, 8 wave32s):
  - Hardware WGP allocation order is `SIMD 0, 2, 1, 3`:
    - `0x01`: 1 wave (`SIMD 0`, `CU 0`)
    - `0x03`: 2 waves (`wave 0 + wave 1` -> `SIMD 0 + SIMD 2`, same physical CU 0)
    - `0x05`: 2 waves (`wave 0 + wave 2` -> `SIMD 0 + SIMD 1`, opposite physical CUs 0 & 1)
    - `0x11`: 2 waves (`wave 0 + wave 4` -> same SIMD 0)
    - `0x0f`: 4 waves (1/SIMD across both CUs)
    - `0xff`: 8 waves (2/SIMD across both CUs)
  - Verify placement in WGP mode and `-mcumode` via `HW_ID1` (as in `placement-probe.md`).
- Missing RDNA 3.5 ISA decodes and scheduler handlers to add first:
  - `amd/insts/decodetable_rdna35.go`: `s_sleep` and `s_wakeup` are not yet in the RDNA 3.5 SOPP table. On RDNA 3.5 (unlike legacy GCN3 where `s_sleep` was opcode `14`):
    - `s_sleep` is SOPP opcode `3` (`SIMM16[6:0]`: `0` = 0 cycles, `N > 0` = approx. `64*(N-1)+1 .. 64*N` cycles)
    - `s_wakeup` is SOPP opcode `52` (wakes all sleeping waves in the same work-group. No-op if none are sleeping)
    - `s_code_end` is SOPP opcode `31` (add if encountered in compiler padding)
  - `amd/timing/cu/scheduler.go`:
    - `issueToInternal` currently gates `s_sleep` on `(IsCDNA3 || IsCDNA4) && inst.Opcode == 14`. Dispatch on `specialInstName(inst) == "s_sleep"` and apply the Study 2 calibrated RDNA 3.5 sleep duration (with `s_sleep 0` costing 0 extra sleep cycles, waking via `comp.TickAt(SleepUntil)`).
    - Add `case "s_wakeup":` in `EvaluateInternalInst` to clear `SleepUntil` (or schedule immediate wakeup after the Study 2 measured wakeup latency) on all waves in `wf.group()` that are currently sleeping.
    - Add `case "s_set_inst_prefetch_distance":` (SOPP opcode `4`, already decoded in `decodetable_rdna35.go:62`, currently a no-op in `default:`) to update per-wave prefetch distance.
  - Verify functional emulation (`amd/emu/`) accepts `s_sleep`, `s_wakeup`, `s_set_inst_prefetch_distance`, `s_clause`, `s_setprio`, `s_delay_alu`, and `s_waitcnt_depctr` cleanly (`-disable-rtm -arch rdna35 -verify`).
- Current scalar, branch, and `s_delay_alu` bottlenecks in MGPUSim:
  - `amd/timing/cu/scalarunit.go`: `ScalarUnit` still uses the legacy 3-stage GCN3 pipeline (`Read -> Exec -> Write`) and only calls `UpdatePCAndSetReady(wf)` in `runWriteStage()`. That holds a single wave `WfRunning` for 3 cycles per scalar instruction (`exec_scalar = 42` for 15 ops in `load-use-delay-probe` Study 1. `75` for 25 ops in Study 2). `amd/timing/cu/cubuilder.go` already supports `ScalarUnitCount` and maps `SIMD i -> ScalarUnits[i%count]` (`SIMD 0/2` -> unit 0, `SIMD 1/3` -> unit 1), currently set to `1`.
  - `amd/timing/cu/branchunit.go`: `ComputeUnit` has only a single `BranchUnit` (no per-CU split), also holds the wave `WfRunning` for 3 cycles (`Read -> Exec -> Write`), and charges `rdna35BranchRedirectCycles = 6` (`5` `fetch_wait` cycles) on a taken buffered branch. `SCCToBranchCycles` is currently `9` from quantized ATT timestamps.
  - `amd/timing/cu/scheduler.go` & `scheduler_timing.go`: `s_delay_alu` is issued via `issueToInternal` (`WfRunning` for 1 full cycle, reported as `special_delay_alu`) instead of executing in zero cycles per RDNA 3.5 ISA §16.2 (*"S_DELAY_ALU may be executed in zero cycles - it may be executed in parallel with the instruction before it"*).
  - `s_getreg_b32` (`amd/insts/decodetable_rdna35.go:97`, SOPK opcode 17) currently runs with ordinary SALU timing, whereas LLVM `SIInstrInfo::isXcntDrain` marks `S_GETREG_B32` as a draining op and `load-use-delay-probe` observed an `8.0`-cycle timer floor and `-22`-cycle Study 1 `SQ_WAVE_CYCLES` deficit (`161` model vs `183` HW on 4 `s_getreg_b32` reads/iter).
- RDNA 3.5 `s_clause`, `s_setprio`, and `s_waitcnt_depctr` semantics:
  - `s_clause`: locks the arbiter for `LENGTH = SIMM16[5:0] + 1` (`2..63`) same-type instructions, with optional `BREAK_SPAN = SIMM16[11:8]` (`1..15`, `0` = no breaks). Legal clause types include VALU, SMEM, VMEM, and LDS. SALU and Branch cannot appear in a clause (ISA §16.2), and `s_delay_alu` must precede `s_clause`, never appear inside it.
  - `s_setprio`: `Priority = {MIN(3, SysPrio[1:0] + UserPrio[1:0]), WaveAge[3:0]}` (`0` lowest, `3` highest).
  - `s_waitcnt_depctr`: `amd/insts/disassembler.go:829-835` already decodes all 7 fields (`DepCtrSaSdst`, `DepCtrVaVcc`, `DepCtrVmVsrc`, `DepCtrHoldCnt`, `DepCtrVaSsrc`, `DepCtrVaSdst`, `DepCtrVaVdst`), but `evalSWaitCntDepCtr` (`amd/timing/cu/scheduler_timing.go:20-49`) currently only enforces `DepCtrVaVdst == 0` when every other field is at its default no-wait value (`usesOnlyVaVdst`), treating `va_sdst`, `va_vcc`, `sa_sdst`, `va_ssrc`, and combined masks as zero-cycle no-ops.
- RDNA 3.5 L0I prefetch and sliding buffer trade-off:
  - Per RDNA 3.5 ISA (`S_SET_INST_PREFETCH_DISTANCE`, SOPP opcode `4`), the 4-line per-wave instruction buffer trades look-ahead against look-behind:
    - `1` (`PREFETCH_1_LINE`): prefetch 1 line ahead of PC. Keep 2 lines behind PC
    - `2` (`PREFETCH_2_LINES`): prefetch 2 lines ahead of PC. Keep 1 line behind PC
    - `3` (`PREFETCH_3_LINES`): prefetch 3 lines ahead of PC. Keep 0 lines behind PC (`0` is reserved)
  - Note that the ISA mentions 64 B lines in §3.2 while `gfx1151/builder.go` currently configures `Log2CachelineSize = 7` / `InstFetchByteSize = 128` (`4 x 128 B = 512 B` window). Study 4 must verify the actual hardware line/buffer boundary (`256 B` vs `512 B`) directly from `SQ_WAIT_IFETCH` and `SQC_ICACHE_HITS` cliffs!
  - In MGPUSim (`amd/timing/cu/cubuilder.go:138-141`, `amd/timing/cu/instfetch.go`), `InstPrefetchLines` and `InstPrefetchPortName` currently require `InstBlockByteSize > 0` (`doBlockFetch`), whereas `gfx1151` currently uses line fetch (`InstBlockByteSize = 0`).

## Location

Create the probe under `amd/tests/deterministic/gfx1151/issue_scale_probe/`:
- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/hip/issue_scale_probe.hip.cpp` and `build.sh`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/main.go`
- Validation comparator: `~/tmp/mgpusim/issue-scale-validation/compare_issue_scale.py` (must exit non-zero on any Study 1-4 gate failure)

## Kernel Studies

Implement separate compile-time kernel symbols for each study/variant (never a large runtime `switch` inside the timed loop) and inspect every compiled kernel with `llvm-objdump -d --mcpu=gfx1151` to confirm exact instruction counts and absence of unwanted compiler waits or spills. Every kernel must write deterministic per-wave checksums verified by both hardware and `-disable-rtm -arch rdna35 -verify`.

### Study 1 - Two-CU SALU, Branch, `s_getreg_b32`, `s_delay_alu`, and SMEM scaling

Measure `M(1024) - M(256)` slopes (both `rocprofv3` `SQ_BUSY_CYCLES`/`SQ_WAVE_CYCLES` and in-kernel shader cycles where applicable) across masks `0x01, 0x03, 0x05, 0x0f, 0xff` in WGP mode and `-mcumode`:
- 1a. Independent vs dependent SALU: unrolled `s_add_u32` (4 independent accumulators vs 1 dependent chain, e.g., 32 ops/iter).
  - Isolates single-wave SALU issue rate (`0x01`), dependent SALU forwarding latency, and 1 vs 2 SALU pipelines per WGP (`0x03` same-CU vs `0x05` opposite-CU, `0x0f` vs `0xff`).
- 1b. Branch throughput and `s_cmp -> s_cbranch_scc` latency:
  - Taken loop branch (`s_cbranch_scc1`) and not-taken inline conditional branch (`s_cbranch_scc0` fallthrough) across `0x01, 0x03, 0x05, 0x0f, 0xff` to test 1 vs 2 `BranchUnit`s per WGP and exact taken/not-taken cost.
  - `s_cmp_lt_u32 -> {0, 1, 2, 4, 8 independent SALU/VALU fillers} -> s_cbranch_scc1` on `0x01` to measure `SCCToBranchCycles` directly from PMC/shader-cycle slopes (replacing the quantized ATT estimate).
- 1c. `s_getreg_b32` latency and `s_delay_alu` issue cost:
  - Single-wave `s_getreg_b32 hwreg(HW_REG_SHADER_CYCLES, 0, 20)` back-to-back and separated by `0, 4, 8, 16` independent SALU/VALU ops (testing both read-to-use latency and back-to-back issue/drain serialization).
  - Identical 16-op independent VALU loop with `0` vs `8` injected `s_delay_alu instid0(NO_DEP)` / non-stalling `s_delay_alu` instructions to directly verify 0-cycle vs 1-cycle issue cost.
- 1d. L0S-hit SMEM (`s_load_b128`) scaling:
  - `8 KiB` scalar ring (`512` * 16 B, inside the 16 KiB per-WGP L0S) with `s_load_b128` + `s_waitcnt lgkmcnt(0)` (and burst-4 `s_load_b128` before `lgkmcnt(0)`) across `0x01, 0x03, 0x05, 0x0f, 0xff`, verifying `SQC_DCACHE_HITS` / `SQC_DCACHE_MISSES` (`0` steady-state misses) to measure L0S hit latency and per-WGP vs per-CU SMEM contention.

### Study 2 - `s_clause`, `s_setprio`, and `s_sleep` / `s_wakeup` arbitration

Use masks `0x11` (same SIMD), `0x03` (same CU, different SIMDs), and `0x05` (opposite CUs), recording per-wave start/end shader-cycle timestamps, `rocprofv3` PMCs, and ATT traces (`grid-x = 20`, target CU 1, SIMD 0):
- 2a. `s_clause` (VALU and SMEM - never SALU):
  - Competing waves on `0x11` (and `0x03` for SMEM) executing unclaused vs `s_clause` lengths `4, 8, 16, 32` (`SIMM16 = 3, 7, 15, 31`) and one `BREAK_SPAN` variant (e.g., length 16 with `BREAK_SPAN = 4`). Check whether `s_clause` itself costs 0 or 1 issue cycle and whether a VALU clause on SIMD 0 affects `0x03` (`SIMD 2`).
- 2b. `s_setprio`:
  - Asymmetric `s_setprio 3` (wave 0) vs `s_setprio 0` (wave 4 on `0x11`, and wave 1 on `0x03`) competing on sustained VALU bursts and on sustained SALU bursts. Measure per-wave completion ratio and `SQ_BUSY_CYCLES`.
- 2c. `s_sleep` and `s_wakeup`:
  - Single-wave `0x01` loop running `s_sleep N` for `N = 0, 1, 2, 4, 8` (`M(1024)-M(256)` slope) to calibrate exact cycles per `s_sleep` unit.
  - Two-wave producer/consumer (`0x11`, `0x03`, `0x05`) where consumer enters `s_sleep 64` and producer runs a known VALU delay then issues `s_wakeup`, measuring early-wakeup latency across same-SIMD, same-CU, and opposite-CU waves.

### Study 3 - `s_waitcnt_depctr` forwarding hazards

Single-wave (`0x01`) loops with `0, 1, 2, 4, 8` independent filler instructions before `s_waitcnt_depctr`, measuring `M(1024)-M(256)` PMC slopes (and ATT on `grid-x = 20`):
- 3a. `va_sdst`: `v_readfirstlane_b32 sN, vM -> [fillers] -> s_waitcnt_depctr depctr_va_sdst(0) -> s_add_u32` (also run without `depctr` if compiler permits, to check hardware scoreboard interlock vs explicit wait).
- 3b. `va_vcc`: `v_cmp_eq_u32 vcc_lo, vM, vK -> [fillers] -> s_waitcnt_depctr depctr_va_vcc(0) -> s_cbranch_vccnz`.
- 3c. `sa_sdst`: `s_add_u32 sN, sN, 1 -> [fillers] -> s_waitcnt_depctr depctr_sa_sdst(0) -> v_add_nc_u32 v0, sN, v0`.
- 3d. `va_ssrc`: `v_add_nc_u32 v0, sN, v0 -> [fillers] -> s_waitcnt_depctr depctr_va_ssrc(0) -> s_add_u32 sN, sN, 1`.
- 3e. Combined mask: one combined `depctr_va_sdst(0) & depctr_va_vcc(0)` loop verifying that `evalSWaitCntDepCtr` handles multi-field masks instead of dropping back to a no-op.

### Study 4 - L0I sequential prefetch, buffer size, and `>512 B` loops

Unrolled `v_add_f32_e32` (4 B/inst, zero inline literals so every instruction is 1 DWORD) loops across footprints `128 B, 192 B, 256 B, 320 B, 384 B, 512 B, 1 KiB, 2 KiB, 4 KiB` (all inside the 32 KiB L0I) plus `64 KiB` (exceeding L0I to measure L0I->GL2 refill latency):
- Run at `0x01` (1 wave) and `0xff` (8 waves) with default prefetch and with explicit `s_set_inst_prefetch_distance 1`, `2`, and `3` emitted before the loop.
- Record `SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES`, `SQ_WAIT_IFETCH`, `SQC_ICACHE_HITS`, `SQC_ICACHE_MISSES`, and `SQC_ICACHE_INFLIGHT_LEVEL`.
- Watch specifically for:
  - The exact loop-footprint cliff where backward branches stop staying buffered (identifying 64 B vs 128 B hardware line size and the `keep_behind = 2 / 1 / 0` shift between `s_set_inst_prefetch_distance 1 / 2 / 3`).
  - Steady-state `SQ_WAIT_IFETCH` on `1-4 KiB` L0I-resident loops as prefetch distance varies from `1` to `3`.
  - Cold/streaming L0I miss penalty at `64 KiB` (`SQC_ICACHE_MISSES` vs `SQ_WAIT_IFETCH`).

## Executor Instructions

Follow this order of operations strictly:
- GPU-idle preflight & hardware protocol:
  - Before every hardware command, verify GPU idle state (`cat /sys/class/drm/card0/device/gpu_busy_percent` <= 2, `pp_dpm_sclk` at `0: 600Mhz *`, `lsof /dev/kfd` empty). If another job is using the GPU, stop immediately and ask the user.
  - Run hardware sweeps strictly sequentially under `./amd/tests/deterministic/gfx1151/gpu_clock.sh run --target 1500 --` (pure SCLK probe. `1500 MHz` also minimizes ATT `SQ_STALL_EN` token-FIFO backpressure). Ramp SCLK for `2-4 s` before timed dispatches and log `pp_dpm_sclk` + `amd-smi metric --clock` (`GFXCLK` ~ `1500 MHz`). Use `M(1024) - M(256)` slopes.
  - Run Go builds, unit tests, and MGPUSim sweeps in parallel across CPU cores.
- ISA decode & functional baseline first:
  - Add RDNA 3.5 SOPP `s_sleep` (opcode `3`), `s_wakeup` (opcode `52`), and `s_code_end` (opcode `31`) to `amd/insts/decodetable_rdna35.go` (plus unit tests in `amd/insts/disassembler_test.go`), and ensure functional emulation handles them cleanly.
  - Build `issue_scale_probe` (HIP + Go harnesses), verify disassembly with `llvm-objdump -d --mcpu=gfx1151`, and verify bit-for-bit functional parity (`-disable-rtm -arch rdna35 -verify`) across all Study 1-4 variants before collecting timing sweeps.
- Collect all Study 1-4 hardware data first, then model mechanisms causally (no compensating constants):
  - Study 1 timing changes:
    - Pipeline `ScalarUnit` for RDNA 3.5 (`amd/timing/cu/scalarunit.go`) to match the Study 1a measured single-wave SALU issue rate (`1` cycle/op via fast wave release + scoreboard result latency, mirroring `SIMDUnit`'s `scoreboardEnabled` path rather than 3-cycle `Read -> Exec -> Write` blocking).
    - Set `ScalarUnitCount = 2` (or keep `1`) strictly from `0x03` vs `0x05` Study 1a/1d evidence. Add per-CU `BranchUnits` (`SIMD 0/2` vs `SIMD 1/3`) only if Study 1b `0x03` vs `0x05` proves two branch units per WGP.
    - Calibrate `SCCToBranchCycles` and branch execution/redirect cycles from Study 1b.
    - Model `s_getreg_b32` latency/serialization from Study 1c (only if Study 1c confirms non-unit latency) and make `s_delay_alu` truly zero-cycle (consume during decode or immediately ahead of the next instruction in `DoIssue` without occupying a cycle in `s.state().Internal` or dropping `DelayALURules`).
    - Calibrate L0S (`16 KiB` per-WGP scalar cache) hit latency from Study 1d.
    - Checkpoint right after Study 1: re-run BOTH `wmma_dualwave_scheduler` (`compare_pmc.py` 54/54) AND `load_use_delay_probe` (`compare_load_use.py`) and record how Study 1 (`161 vs 183`) and Study 2 `ring=64` (`+8.5%`) move before touching Studies 2-4!
  - Study 2 timing changes:
    - Refine `s_clause` (`BREAK_SPAN`, 0-vs-1-cycle issue cost, exact SIMD/CU lock scope, and `WavefrontStateTracker.waveBlockedByOtherClause` alignment), `s_setprio` (`issueBefore` across SALU/VALU), and RDNA 3.5 `s_sleep`/`s_wakeup` (`amd/timing/cu/scheduler.go`, `issuearbiter.go`, `scheduler_timing.go`).
  - Study 3 timing changes:
    - Replace the narrow `usesOnlyVaVdst` check in `evalSWaitCntDepCtr` (`amd/timing/cu/scheduler_timing.go`) with explicit tracking for `va_vdst`, `va_sdst`, `va_vcc`, `sa_sdst`, and `va_ssrc` (supporting combined masks cleanly) calibrated from Study 3a-3e, and classify blocked `s_waitcnt_depctr` waits accurately in `WavefrontStateTracker`.
  - Study 4 timing changes:
    - Enable sequential L0I prefetch and per-wave `s_set_inst_prefetch_distance` look-ahead / keep-behind window behavior (either by adopting upstream `InstBlockByteSize` + `InstPrefetchLines` in `amd/timing/cu/instfetch.go` or extending line fetch, matching the hardware line size and keep-behind cliff measured in Study 4) and calibrate L0I->GL2 refill latency at `64 KiB`, ensuring `<= 512 B` loops preserve the `5.0`-cycle fetch wait on `wmma_dualwave_scheduler`.
- Validation before concluding:
  - Run `go build ./...`, `golangci-lint run ./... --timeout=10m`, and `go test ./amd/insts ./amd/emu/gcn3 ./amd/timing/cu ./internal/architecture`.
  - Add targeted unit tests for every new timing rule (`ScalarUnit`, zero-cycle `s_delay_alu`, `s_sleep`/`s_wakeup`, `s_waitcnt_depctr`, `s_set_inst_prefetch_distance` / L0I prefetch).
  - Run `compare_pmc.py` (54/54 pass), `compare_load_use.py` (all gated cells pass, noting updated Study 1 / Study 2 `ring=64` errors), and `compare_issue_scale.py` (all Study 1-4 gates pass).
  - Update `issue-scale-probe.md`, `load-use-delay-probe.md` (if Study 1/Study 2 residuals close), `timing-infrastructure.md`, and `plan.md` with measured tables and remaining limits.

## Exit Gate

Before moving to `lds-fragment-probe.md`:
- Zero regressions on `placement-probe`, `wmma-dualwave-scheduler.md` (`compare_pmc.py` 54/54 pass: busy MAPE `<= 2.0%`, worst `<= 3.5%`. Wave MAPE `<= 2.5%`, worst 1-wave `<= 3.5%`, worst multi-wave `<= 5.0%`), and `load-use-delay-probe.md` (`compare_load_use.py` pass).
- Exact deterministic deltas for `SQ_INSTS_ALL`, `SQ_INSTS_SALU`, `SQ_INSTS_VALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES`.
- Study 1 SALU, branch, `s_getreg_b32`, `s_delay_alu`, and L0S SMEM slopes at `0x01, 0x03, 0x05, 0x0f, 0xff` within 3.5% of hardware.
- Study 2 `s_clause`, `s_setprio`, and `s_sleep`/`s_wakeup` per-wave completion ratios and `SQ_BUSY_CYCLES` slopes within 5%.
- Study 3 `s_waitcnt_depctr` (`va_sdst`, `va_vcc`, `sa_sdst`, `va_ssrc`, combined) hazard latencies within 1 cycle of hardware PMC/ATT slopes.
- Study 4 `SQ_WAIT_IFETCH` and `SQC_ICACHE_HITS`/`MISSES` slopes on `128 B - 4 KiB` L0I-resident loops and `64 KiB` L0I-miss loops within 5% (and `< 1.5` fetch-wait cycles/iteration error on `<= 2 KiB` prefetched loops).
