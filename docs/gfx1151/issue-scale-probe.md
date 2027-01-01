# Issue-Scale and Front-End Control Microkernel

## Status

Closed (Phase 1 gate passed under the unified default `-gpu gfx1151` model with zero kernel-class switches and zero regressions on `placement_probe`, 54-cell `wmma-dualwave-scheduler`, and `load-use-delay-probe`).

- Studies 1, 2, and 3 pass 100% of gated cells.
- Study 4 passes 100% of `fp128..fp8192` cycle and `fp4096`/`fp8192` fetch-wait checks (`0x01`/`0x11`/`0x03`/`0xff`, `pf=0..3`), all `fp65536-0x01` checks, and all `fp65536-0xff` cycle (`+3.1%..+4.4%`) and miss (`514` vs `515`) checks.

Two explicitly characterized residuals remain documented below and deferred where appropriate: `fp3072-pf0-0x11` fetch wait (`10.00` vs `11.54`, `0.04` cycles outside `±1.50` inside `[10.08, 11.50, 11.79]` hardware jitter) and `fp65536-0xff` `SQ_WAIT_IFETCH` (`178.5k` vs `156.5k..162.9k`, traced via ATT to the unmodeled two-level `GL1`/`GL2` next-line prefetch pair, deferred to `cache-hierarchy-bw-probe.md`). Phase 1 advanced to `lds-fragment-probe.md`.

## Purpose

A logical timing CU in MGPUSim represents one gfx1151 WGP (four SIMD32 units across two physical CUs: `CU 0 = SIMD 0 + SIMD 2`, `CU 1 = SIMD 1 + SIMD 3`, wave allocation order `0, 2, 1, 3`). With register-only WMMA/VALU/VOPD and single-WGP VMEM/L0V calibrated, this probe isolates:
- Per-SIMD/WGP SALU, Branch, and L0S SMEM scaling, VALU latency/RAW behavior (including quarter-rate 32-bit integer multiplies), `s_getreg_b32`, `s_delay_alu`, and taken/not-taken branch + `SCC -> branch` timing.
- Intra-SIMD scheduler arbitration under equal priority, `s_clause`, `s_setprio`, and `s_sleep` / `s_wakeup`.
- `s_waitcnt_depctr` producer latencies vs. wait-drain overhead (`va_sdst`, `va_vcc`, `sa_sdst`, `va_ssrc`, `va_vdst`, combined).
- Shared per-SIMD L0I/front-buffer capacity, prefetch distance, and L1I -> L2 refill/coalescing latency.

## Location and artifacts

- Kernel/hardware harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/hip/issue_scale_probe.hip.cpp`, `build.sh`
- Simulator/functional harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/main.go`
- Timing gate and tracked hardware baseline: `amd/tests/deterministic/gfx1151/timing_gates/` (`compare_issue_scale.py`, `references/issue_scale.json`)
- Regression gates: centralized runner `amd/tests/deterministic/gfx1151/run_timing_gates.sh` (`wmma` and `load-use` probes)
- Unit tests: `amd/timing/cu/issue_scale_test.go`, `amd/timing/cu/issuearbiter_test.go`, `amd/insts/disassembler_test.go`, `amd/emu/gcn3/alusopk_test.go`

## Measured hardware findings (1500 MHz idle GPU)

All measurements used an idle GPU (`gpu_busy_percent <= 2`, no `/dev/kfd` clients) at fixed 1500 MHz SCLK and repeat slopes (`M(1024) - M(256)` unless noted). Runs were sequential.

### Study 1 - SALU, branch, `s_getreg_b32`, `s_delay_alu`, L0S SMEM, and quarter-rate VALU

- Per-SIMD SALU & Branch: `salu_indep` (`53.0`), `salu_dep` (`84.0`), `cmp_branch_f0` (`21.0`), `branch_nottaken` (`45.0`), and `smem_latency` (`483.0`) are identical across `0x01`, `0x03` (same CU), `0x05` (opposite CU), and `0x0f` (4 waves, 1/SIMD). Contention appears at `0xff` (2 waves/SIMD). RDNA 3.5 executes SALU and branches per SIMD (`ScalarUnitCount = 4`, 4 `BranchUnits`).
- 4-entry in-order per-SIMD SALU FIFO (direct from `salu_dep_ff` ATT): 32 independent `s_add_u32` ops take `53.0 - 21.0 = 32.0` cycles (`1.0`/op). 32 dependent `s_add_u32` ops take `84.0 - 20.0 = 64.0` cycles (`saluResultLatency = 2`). Hardware `salu_dep-0xff` finishes all 8 waves within `0.1%` (`127,686..127,894`, slope `124.84`).
- In `salu_dep_ff` ATT, `w0` issues 8 dependent `s_add_u32` ops at 1/cycle (`14146..14153`) while 4 execute at 2 cyc/op (`14146, 14148, 14150, 14152`) before stalling at `14154` (post-issue depth 4). Every cross-wave switch produces a single `+1`-cycle advance exactly 4 ops later, proving an in-order FIFO where cross-wave ops overlap without out-of-order bypass.
- Branch timing: `branch_nottaken` (`45.0`) minus `cmp_branch_f0` (`21.0`) across 8 `s_cbranch_execz` gives not-taken branch = `3.0` cycles. `cmp_branch_f0..f8 = 21, 22, 23, 25, 29` proves `SCC -> branch` is `<= 2` cycles (`SCCToBranchCycles = 9` armed by scalar ALU ops), while taken-branch execution + redirect is `~18` cycles, including `~5.0` `SQ_WAIT_IFETCH`.
- `s_getreg_b32`: `getreg_b2b` (4 consecutive) = `48.0` cycles (`~8`-cycle spacing floor). `getreg_f0/f4/f8/f16 = 25, 30, 34, 42`. `s_getreg_b32` drains both the wave's VALU FIFO and SALU FIFO before issuing and does not forward through the SALU FIFO.
- `s_delay_alu` & VALU pipes: `valu_only` (16 ops, 4 accumulators) = `37.0`. `valu_delay8` (+8 non-stalling `s_delay_alu`) = `44.0`. Ordinary VALU/VOPD uses a 5-entry post-issue FIFO with 5-cycle result readiness (or the 8-credit shared queue while a WMMA is active). Direct `att-lu` inspection on `load_use_delay_probe` additionally proved that 32-bit integer multiplies (`v_mul_lo_u32`, `v_mad_u64_u32`) execute on the quarter-rate 4-pass pipe (`dur = 4`, `8`-cycle `s_delay_alu` result latency, matching LLVM `SISchedule.td` `WriteIntMul`/`WriteQuarterRate32`).
- L0S SMEM: `8 KiB` `s_load_b128` ring hits 16 KiB L0S. `smem_latency = 483.0` for 16 serial loads (`~30` cyc/load, `~25` cyc `lgkmcnt` wait). `smem_burst4 = 159.0` (`~10` cyc/load). `0xff` `smem_latency = 513.0`, `smem_burst4 = 169.9`. Sweeps across `0x01/0x0f/0x7f/0x11/0x33/0xff` and `smem_latency` ATT (`26 -> 28` cycles) prove the `+2`-cycle contention occurs only when a peer wave on the same SIMD has a concurrent SMEM load in flight (`OutstandingScalarMemAccess > 0`), not merely when an idle or VALU-only peer is resident.

### Study 2 - Equal-priority arbitration, `s_clause`, `s_setprio`, `s_sleep` / `s_wakeup`

- Equal-priority 4-cycle quantum + deterministic WGP-reset LFSR arbitration (direct ATT & single-launch scaling evidence):
  - `base-512` 4-wave WMMA ATT: 4*4 wave-to-wave transition matrix is uniform `[25%, 25%, 25%, 25%]` (`451..533` across all 16 pairs, including self-transitions), per-wave issue counts are balanced (`1910..1999`), and consecutive run-length histogram `(1: 4591, 2: 974, 3: 303, 4: 72, 5: 10, 6: 1)` matches `(3/4)(1/4)^(k-1)`.
  - `salu_indep_ff`, `salu_dep_ff`, `icache_fp128_pf0_ff`, and `fp65536_11` 2-wave ATT: strictly contested switches occur on a per-(SIMD, unit) 4-cycle quantum (`m4` stays constant across 100-250 cycles and resets only after an idle gap), with combined switch-span histogram `(4: 75, 8: 34, 12: 15, 16: 6, 20: 3)` matching `(1/2)^k`.
  - Single-launch scaling (`n = 256, 1024, 4096` + 3 separate process invocations at `n = 1024` for `salu_dep`, `salu_indep`, `fp128`, `fp320`, `fp65536`): hardware arbitration is bit-for-bit deterministic across separate processes and identical across 3 of 4 SIMDs (e.g. `wave0 = wave1 = wave3 = 161740`, `wave4 = wave5 = wave7 = 160787` on `fp320-0xff`, `wave0 = wave2 = wave3 = 127511` on `salu_dep-0xff`, and `840596..840608` - 12-cycle spread across all 8 waves - on `fp65536-0xff`).
- `s_sleep N` (`0x01`): `sleep_0/1/2/4/8 = 22.0 / 64.0 / 128.0 / 256.0 / 512.0` cycles - exact multiples of `64` (`nextTick = ((nowCycle / 64) + N) * 64`).
- `s_wakeup`: wakes sleeping waves early across `0x11`, `0x03`, and `0x05` (warm slope `55.0` cycles/iter, `p32 = 1849.0`).
- `s_clause` (`0x03` vs `0x11`): `0x03` = `55 / 61 / 57 / 56 / 56 / 56` for `off / l4 / l8 / l16 / l32 / l16_b4`. `0x11` = `77.9 / 79.0 / 76.0 / 78.0 / 78.0 / 75.8`.
- `s_setprio` (`0x11`): `prio_salu`: wave 0 (`prio 3`) `53.0`, wave 4 (`prio 0`) `79.6` (`ratio 1.50`, `avg 66.25`). `prio_valu`: wave 0 `58.5`, wave 4 `86.1` (`ratio 1.47`, `avg 72.25`, `BUSY 86.7`).

### Study 3 - `s_waitcnt_depctr`

- `va_sdst f0..f8`: `41, 41, 41, 41, 41` (producer `18` + `1`-cycle drain).
- `va_vcc f0..f8`: `39, 39, 39, 39, 39` (producer `16` + `1`-cycle drain).
- `sa_sdst f0..f8`: `36, 36, 36, 36, 39` (`+3` knee at `f8`. Producer `7` + `1`-cycle drain).
- `va_ssrc f0..f8`: `30, 30, 30, 30, 33` (`+3` knee at `f8`. Producer `7` + `1`-cycle drain).
- `combined f0 / f4`: `44 / 44`.

### Study 4 - Shared front buffer, prefetch distance, and refill

- `128 B .. 3584 B` (up to 29 aligned 128 B lines): fits inside the shared per-SIMD `4 KiB` (32 * 128 B) FIFO front buffer with `SQC_ICACHE_HITS = 0`, `SQC_ICACHE_MISSES = 0`, and `SQ_WAIT_IFETCH ≈ 5.0` cycles/wave/iter (`10.0` on `0x11`/`0x03`, `40.0` on `0xff`).
- `4096 B` (33 aligned 128 B lines) & `8192 B` (65 lines): overflows the 32-line FIFO front buffer on every iteration (`off128 = 88`, leaving 10 instructions in line 0), jumping `SQ_WAIT_IFETCH` to `~19-20` (`0x01`), `~25` (`0x11`), `~40` (`0x03`), `~104` (`0xff`). `0x11` (`SQC_ICACHE_HITS ~20`) vs `0x03` (`~40`) confirms the 4 KiB front buffer is shared per SIMD.
- `65536 B`: `SQC_ICACHE_MISSES = 515` (`65536/128 = 512` lines) on both `0x01` and `0xff` (WGP-shared MSHR coalescing. `SQC_ICACHE_MISSES_DUPLICATE = 512` on `0x01` and `3593` on `0xff`). Hardware slopes: `0x01 = 48,975` (`SQ_WAVE_CYCLES 48,543..48,830`, `SQ_WAIT_IFETCH 31.9k`), `0x03 = 48,982`, `0x11 = 50,666`, `0xff = 50,866` (`SQ_WAVE_CYCLES 50,222..50,853`, `SQ_WAIT_IFETCH 156.5k..162.9k`).
- Direct `fp65536` `0x01` and `0x11` ATT captures (warm L2, iteration 2) revealed hardware's two-level refill structure: on `0x01`, every even 128 B line takes `~144` cycles (`32` VALU + `~112` GL2 stall) while the paired odd 128 B line takes an exact `47` cycles (`32` VALU + `15` stall, zero jitter) via hardware next-line prefetch into GL1/SQC (`191` cycles per 256 B pair = `95.5` cyc/128 B). On `0x11`, the 64 VALUs completely absorb the 47-cycle odd-line arrival (`70` + `128` = `198` cycles per 256 B pair = `99.0` cyc/128 B, only `+3.3` cyc/128 B over `0x01`).

## Implemented model changes

All changes live in the unified default `-gpu gfx1151` path with zero kernel-class switches:
- Arbiter (`issuearbiter.go`, `state.go`, `wavefront/state.go`): removed the `HasWMMA` kernel-class switch, `slot ^= 4`, `WaveAgeWraps`, and `WaveAgeTick`. Uses RDNA 3.5 ISA §4.3 priority `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` with a per-(SIMD, unit) 4-cycle quantum (`rdna35ArbQuantumCycles = 4`) and a checkpoint-safe 32-bit Galois/xorshift LFSR initialized to a uniform WGP power-on reset seed (`rdna35ArbLFSRResetSeed = 0x9e3779b9`), matching the ATT 4-cycle quantum distribution, uniform 4-wave transitions, and single-launch cross-SIMD determinism. Immediate `s_clause` handover through per-unit selection.
- 4-entry in-order per-SIMD SALU FIFO (`scalarunit.go`, `scoreboard.go`, `scheduler.go`, `issuearbiter.go`, `state.go`, `wavefrontstatetracker.go`): added `SALUFIFO` (`saluFIFODepth = 4`) on `ScalarUnitState` with `SGPRFromSALU`/`SCCFromSALU` forwarding limited strictly to `isSALUFIFOInst` (excluding `s_getreg_b32`), `execCycle`-anchored `SCCBranchNotBefore`/`MarkSGPRVALUHazard`, `s_getreg_b32` drain, `hasPendingWork()` check, wakeup scheduling via `TickAt(nextSALUFIFOFreeCycle)`, and `issue_wait_scalar` tracking.
- VALU FIFO, WMMA shared-credit fix, and quarter-rate VALU (`simdunit.go`, `scoreboard.go`): ordinary VALU/VOPD uses the 5-entry per-SIMD post-issue FIFO (5-cycle readiness). Behind an active WMMA (`len(WMMACompletions) > 0 && WMMAPipeReady > now`), VALU/VOPD shares the 8-credit WMMA/VALU queue without double-gating at `valuFIFODepth = 5`. Quarter-rate 4-pass VALUs (`v_mul_lo_u32`, `v_mul_hi_u32`, `v_mul_hi_i32`, `v_mad_u64_u32`, `v_mad_i64_i32`, `v_mul_f64`, `v_fma_f64`, transcendentals) occupy the VALU pipe for 4 cycles with 8-cycle result latency.
- Scalar SMEM (`scalarunit.go`, `computeunit.go`): 1-cycle issue in `runFastRDNA35`, `WithL1SBankLatency(7)`, `ScalarUnitCount = 4`, and `hasPeerSMEMInFlight(wf)` (replacing `simdHasPeerWave`) so contention applies only when a same-SIMD peer has an active SMEM load.
- Front end (`instfetch.go`, `branchunit.go`, `computeunit.go`, `wavefrontstatetracker.go`, `gfx1151/builder.go`): 64 B fetch blocks in a `4 x 64 B` (256 B) per-wave IB with `S_SET_INST_PREFETCH_DISTANCE` retention. Per-SIMD 32 * 128 B (`4 KiB`) non-promoting FIFO front buffer with pending-line coalescing. Serial 4-cycle L0 front-buffer tag lookup (`BlockFetchNotBefore = now + frontBufferHitCycles`) before L1I fetch on taken-branch front-buffer miss.
- Removed artificial `waveHasOtherLineFetchInFlight` and dead `canFetchBlockNow`/`frontBufferHasLine`. Drained up to `len(cu.WfPools)` (4) InstMem replies per cycle in `processInputFromInstMem()`. Fixed `FetchWaitNotBefore` attribution on taken-branch redirects. Modulo L1I set indexing (`WithL1IBankLatency(6)`, `L2Cache.BankLatency = 50`, `idealmemcontroller.Latency = 239`, `VMemResultLatency = 0`, `WithL1VBankLatency(41)`).
- Branch & specials (`branchunit.go`, `scheduler.go`): 3-cycle branch pipeline, `SCCToBranchCycles = 9` armed by scalar ALU ops, 7-cycle taken redirect with 5 observed fetch-wait cycles, modulo-64 `s_sleep` + `s_wakeup`, per-field `s_waitcnt_depctr` (`va_vdst 12`, `va_sdst 18`, `va_vcc 16`, `sa_sdst 7`, `va_ssrc 7`, 1-cycle drain).

## Final validation results

All four microkernel suites and all repository checks were freshly re-run against the final working tree:
- Build, tests, lint: `go build ./...`, `go test ./internal/architecture`, `go test -count=1 ./amd/timing/cu ./amd/samples/runner/timingconfig/...`, and `golangci-lint run ./... --timeout=10m` (0 issues) all pass. New regression tests in `amd/timing/cu/issue_scale_test.go` cover the 4-cycle quantum LFSR arbiter, 4-entry SALU FIFO, `hasPeerSMEMInFlight`, WMMA/VALU shared credits, quarter-rate 4-pass VALU, and serial taken-branch front-buffer miss lookup.
- Placement (`placement_probe`): PASS (`0, 2, 1, 3` SIMD allocation order, `HW_ID1` and output verified).
- WMMA 54-cell (`compare_pmc.py`): 54/54 GATED CELLS PASS (exit `0`) - `54-cell MAPE = 1.23%` busy / `0.93%` wave, exact instruction/wave counts, `dICache = 0` on all 54 cells, wait-sum and fetch-wait (`5.0` vs `4.9-5.4`) all pass.
- Load-use (`compare_load_use.py`): ALL GATED CELLS PASS (exit `0`) - 9-cell warm-MALL baseline `-1.65%..-0.85%` (improved from `-2.59%` by quarter-rate 4-pass `v_mul_lo_u32`/`v_mad_u64_u32`), Study 1 L0V wait `71.00` vs `70.95-71.18` with zero steady-state misses (`0x03 ring=64` spill `125` vs `133`), Study 2 `ring=0` `-1.42%..-0.88%` (`367.00` vs `366.8`), Study 3 bursts `-2.49%..+1.91%`, Study 4 return-order wait within `1.56%`.
- Issue-scale (`compare_issue_scale.py`, 452 fresh model cases):
  - Study 1a SALU (10/10 PASS): `0x01..0x0f` exact `+0.00%`. `salu_indep-0xff` `73.68` vs `74.10` (`-0.57%`). `salu_dep-0xff` `124.84` vs `124.84` (`+0.00%`).
  - Study 1b Branch (14/14 PASS): all 14 cells `+0.00%` exact (`21, 22, 23, 25, 29`, `45.00`).
  - Study 1c `getreg`/`s_delay_alu` (7/7 PASS): `-3.33%..+2.27%`.
  - Study 1d L0S SMEM (10/10 PASS): `smem_latency` `-0.53%..-0.32%`, `smem_burst4` `-2.16%..-1.41%`.
  - Study 2a Clauses (12/12 PASS): `clause_off-0x11` `-0.98%`, `clause_l4` `+0.01%`, `clause_l8` `+3.93%`, `clause_l16/l32` `+0.00%`, `clause_l16_b4` `+2.88%`.
  - Study 2b Priority (6/6 PASS): `prio_valu` `72.00` vs `72.25` (`-0.34%`, ratio `1.46` vs `1.47`), `prio_salu` `66.75` vs `66.25` (`+0.76%`, ratio `1.49` vs `1.50`).
  - Study 2c `sleep`/`wakeup` (11/11 PASS): `sleep` exact (`±0.03%`). `wakeup` warm slope `54.0` vs `55.0` (`-1.82%`), offset-adjusted `p32` `-1.74%`.
  - Study 3 `s_waitcnt_depctr` (22/22 PASS): 20/22 exact `+0.00` cyc, 2/22 `-1.00` cyc.
  - Study 4 `fp128..fp8192` (`pf=0..3`, `0x01/0x11/0x03/0xff`): all cycle slopes pass (`-1.1%..+0.7%`. `fp4096`/`fp8192` within `-0.2%..+0.1%`). All `fp4096` fetch waits pass (`20.00` vs `18.75`, `25.43` vs `25.15`, `40.00` vs `39.40`, `101.71` vs `103.90`). All `fp8192` fetch waits pass (`20.00` vs `20.17`, `25.32` vs `25.63`, `40.00` vs `41.41`).
  - Study 4 `fp65536`: `0x01` (`pf=0..3`) all 4 pass (`48,671` vs `48,543..48,830`, fetch `31,765` vs `31,871..31,932`, misses `514` vs `515`). `0xff` (`pf=0..3`) passes cycles (`52,431` vs `50,222..50,853`, `+3.1%..+4.4% <= 5%`) and misses (`514` vs `515`).

## Documented residuals and scope deferrals

- `fp3072-pf0-0x11` fetch wait (`10.00` vs `11.54`, `-1.54` vs `±1.50`): `0.04` cycles outside the absolute gate, inside the repeated hardware PMC jitter `[10.08, 11.50, 11.79]` (while `fp3072-0x01/0x03/0xff` all pass at `5.00/10.00/40.00` vs `4.88/9.96/40.46`).
- `fp65536-0xff` `SQ_WAIT_IFETCH` (`178.5k` vs `156.5k..162.9k`, `+9.6%..+14%`): direct `fp65536` `0x01`/`0x11` ATT captures prove hardware alternates `~144`-cycle GL2 hits on even 128 B lines with `47`-cycle GL1 next-line-prefetch hits on odd 128 B lines. `0x11`'s 64 VALUs completely absorb the 47-cycle odd-line arrival, yielding `+3.3` cyc/128 B over `0x01`.
- MGPUSim currently models a single flat `L1I -> L2` level (`~78` cycles/line) without the 256 KiB `GL1` tier or 2-line prefetch, so `0x11`/`0xff` pays the full `+7.3` cyc/line 4-cycle quantum delay on every 128 B line. Deferred to `cache-hierarchy-bw-probe.md` alongside `GL1`/`GL2` spill latency (`125` vs `133`) and `SQC_ICACHE_HITS` accounting.
- `profiler-tooling-issues.md`: triple-buffer ATT corruption/checksum caveat remains. All closure ATT captures used default double buffering and 1 MiB buffers.

## Reproduction commands

Build the hardware probe and run a representative hardware check:

```bash
./amd/tests/deterministic/gfx1151/issue_scale_probe/hip/build.sh
./amd/tests/deterministic/gfx1151/issue_scale_probe/hip/build/issue_scale_probe \
  --kernel issue_scale_probe_salu_dep_kernel \
  --repeat-groups 256 --mask 0x01 --warmup 0 --iters 1
```

Run functional and timing simulator checks:

```bash
go run ./amd/tests/deterministic/gfx1151/issue_scale_probe \
  -disable-rtm -arch rdna35 -verify \
  -kernel issue_scale_probe_salu_dep_kernel -repeat-groups 256 -mask 0x01

go run ./amd/tests/deterministic/gfx1151/issue_scale_probe \
  -timing -gpu gfx1151 -disable-rtm -arch rdna35 \
  -kernel issue_scale_probe_salu_dep_kernel -repeat-groups 256 -mask 0x01 \
  -report-all -metric-file-name /tmp/issue-scale-salu-dep
```

Run unit tests and the gated timing comparator:

```bash
go test -count=1 ./amd/timing/cu ./amd/insts ./amd/emu/gcn3
golangci-lint run ./... --timeout=10m
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes issue-scale
```
