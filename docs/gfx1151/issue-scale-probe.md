# Issue-Scale and Front-End Control Microkernel Plan

## Status

Planned next after `load-use-delay-probe.md` passes its exit gate.

## Purpose

A logical timing CU in MGPUSim represents one gfx1151 WGP (four SIMD32 units across two physical CUs: `SIMD 0/2` and `SIMD 1/3`). While the earlier 8-wave burst blowup was traced to a WGP-wide `s_clause` bug (fixed in `load-use-delay-probe.md`), four real front-end and scheduler mechanisms remain uncalibrated and are prerequisites for GEMM and FlashAttention:
- two-CU-per-WGP partitioning of `ScalarUnit`, `BranchUnit`, and SMEM issue (`SIMD 0/2` vs `SIMD 1/3`, and `-mcumode` vs WGP mode)
- scheduler arbitration under `s_clause` (hard clauses up to 32 instructions), `s_setprio` (`0..3`), and `s_sleep` / `s_wakeup`
- `s_waitcnt_depctr` forwarding latencies on `va_sdst`, `va_vcc`, and `sa_sdst` (`v_readfirstlane_b32` and `v_cmp` feeding SALU or conditional branches)
- multi-line sequential L0I instruction prefetch (`InstPrefetchLines = 1..3`, `s_set_inst_prefetch_distance`) and cold 128 B L0I miss latency on loops exceeding the 512 B per-wave instruction buffer

This microkernel isolates those four mechanisms without VMEM or LDS traffic.

## Kernel Studies

Implement separate compile-time kernel symbols (never a large runtime `switch` inside the timed loop) and verify every built kernel with `llvm-objdump -d --mcpu=gfx1151`:
- Study 1 - Two-CU SALU, Branch, and SMEM scaling (plus direct `s_cmp -> s_cbranch_scc` latency):
  - Independent SALU-only (`s_add_u32`), dependent SALU chain, taken/not-taken branch loops (including `0, 1, 2, 4, 8` filler ops between `s_cmp` and `s_cbranch_scc0/1` to calibrate `SCCToBranchCycles` from PMC/shader-cycle slopes rather than quantized ATT `Idle` timestamps), and L0S-hit `s_load_b128` loops (`8 KiB` scalar ring).
  - Run with placement masks `0x01` (1 wave on `SIMD 0`), `0x03` (`wave 0 + wave 1` -> `SIMD 0 + SIMD 2` on the same CU half `CU 0`, per WGP allocation order `0, 2, 1, 3`), `0x05` (`wave 0 + wave 2` -> `SIMD 0 + SIMD 1` on opposite CU halves `CU 0 + CU 1`), `0x0f` (4 waves, 1/SIMD), and `0xff` (8 waves, 2/SIMD), in both WGP mode and CU mode (`-mcumode`).
  - Comparing `0x03` (same CU) against `0x05` (opposite CUs) directly isolates whether SALU, branch, and SMEM ports are duplicated per physical CU (`SIMD 0/2` vs `SIMD 1/3`) or shared across the WGP.
- Study 2 - Clause, priority, and sleep/wakeup arbitration:
  - Two co-resident waves on the same SIMD (`0x11`, `wave 0 + wave 4`) and on the same CU (`0x03`, `wave 0 + wave 1`) executing competing VALU/SALU bursts:
    - `s_clause` lengths `4, 8, 16, 32` vs unclaused issue
    - asymmetric `s_setprio 0` vs `s_setprio 3` (measuring per-wave completion skew via shader-cycle timestamps and ATT)
    - `s_sleep` durations and `s_wakeup` latency
- Study 3 - `s_waitcnt_depctr` forwarding hazards:
  - Single-wave loops measuring `v_readfirstlane_b32 -> s_waitcnt_depctr depctr_va_sdst(0) -> s_add_u32`, `v_cmp_eq_u32 -> depctr_va_vcc(0) -> s_cbranch_vccnz`, and `s_mov_b32 -> depctr_sa_sdst(0) -> v_add_nc_u32` with `0, 1, 2, 4, 8` independent filler instructions before the wait.
- Study 4 - L0I sequential prefetch and >512 B loop fetch:
  - Unrolled `v_add_f32` / `s_nop` loops of `256 B` (2 lines), `512 B` (4 lines), `1 KiB` (8 lines), `2 KiB` (16 lines), and `4 KiB` (32 lines, inside the 32 KiB L0I) at 1 and 8 waves, with default prefetch and explicit `s_set_inst_prefetch_distance` (`0, 1, 2, 3`), plus a `64 KiB` loop exceeding L0I to measure L0I->GL2 refill latency.

## Executor Instructions

- Run hardware benchmarks strictly sequentially under `./amd/tests/deterministic/gfx1151/gpu_clock.sh run --target 1500 --` using `M(1024) - M(256)` repeat-group slopes (`rocprofv3` counters: `SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, `SQ_WAIT_INST_SCA`, `SQ_WAIT_INST_VALU`, `SQ_WAIT_IFETCH`, `SQC_ICACHE_HITS`, `SQC_ICACHE_MISSES`, `SQC_ICACHE_INFLIGHT_LEVEL`, `SQ_INSTS_SALU`, `SQ_INSTS_VALU`, `SQ_INSTS_BRANCH`, plus ATT on `grid-x=20` for Study 2/3). Run Go builds, tests, and simulator sweeps in parallel across CPU cores.
- Model two `BranchUnit` instances per WGP if Study 1 `0x03` vs `0x05` confirms independent per-CU branch units, and ensure `ScalarUnit` / `BranchUnit` partitioning preserves multi-wave phase stability on the WMMA suite.
- Implement `depctr_va_sdst`, `depctr_va_vcc`, and `depctr_sa_sdst` latencies in `evalSWaitCntDepCtr` (`amd/timing/cu/scheduler_timing.go`) from Study 3 rather than treating non-`va_vdst` masks as zero-cycle no-ops.
- Enable line-based or block-based L0I sequential prefetch for RDNA 3.5 (`InstPrefetchLines` and `s_set_inst_prefetch_distance`) from Study 4 so loops `> 512 B` hit L0I without artificial demand-fetch stalls while loops `<= 512 B` remain untouched.

## Exit Gate

Before moving to `lds-fragment-probe.md`:
- Zero regressions on `wmma-dualwave-scheduler.md` (`compare_pmc.py` 54/54 pass) and `load-use-delay-probe.md` (`compare_load_use.py` pass).
- Exact deterministic deltas for `SQ_INSTS_ALL`, `SQ_INSTS_SALU`, `SQ_INSTS_VALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES`.
- Study 1 SALU/branch/SMEM slopes at `0x01, 0x03, 0x05, 0x0f, 0xff` within 3.5% of hardware.
- Study 2 `s_clause` and `s_setprio` per-wave completion ratios and `SQ_BUSY_CYCLES` slopes within 5%.
- Study 3 `depctr` hazard latencies within 1 cycle of hardware ATT/PMC slopes.
- Study 4 `SQ_WAIT_IFETCH` and `SQC_ICACHE_HITS` slopes on `1-4 KiB` L0I-resident loops within 5% (and `< 1.5` fetch-wait cycles/iteration error on `<= 2 KiB` prefetched loops).
