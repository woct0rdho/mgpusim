# Launch, Multi-WG Residency, Epilogue LDS, and Hot VALU Probe Plan

## Status

Complete (9th and final Phase 1 microkernel. All 9 Phase 1 timing gates and anchored Feather correctness matrices pass, clearing entry to Phase 2 Feather `mm_fp16` timing validation).

## Purpose

The first eight Phase 1 microkernels (`placement-probe`, `wmma-dualwave-scheduler`, `load-use-delay-probe`, `issue-scale-probe`, `lds-fragment-probe`, `wmma-hazard-and-vgpr-probe`, `vmem-burst-port-probe`, `load-wmma-dualwave-scheduler`) and `cache-hierarchy-bw-probe` cover steady-state single-WG inside-WGP execution and off-WGP memory hierarchy bandwidth/latency. Disassembly of all 120 specializations of Feather `mm_fp16` (`~/feather-ops/csrc/hip_kernel_fp16.cu`) exposed four remaining hardware mechanisms that directly affect real `mm_fp16` (and `scaled_mm` / `FeatherAttn`) performance and were previously uncalibrated or still using legacy GCN3 defaults:
- CP/MEC dual-clock kernel launch/completion overhead, 2-SE SPI workgroup dispatch pacing, and intra-WG wave launch skew.
- Multi-workgroup WGP co-residency (`1..4` WGs/WGP across `16..64 KiB` LDS/WG) and early VGPR release via `s_sendmsg(MSG_DEALLOC_VGPRS)` (`0x03`, ISA §5.3 Table 15) prior to `s_endpgm` store-ack drain (`vscnt(0)`).
- Epilogue sub-dword LDS staging (`ds_store_b16`, `ds_store_b16_d16_hi`), native 2-byte alignment, sub-dword coalescing, unaligned odd-byte RMW, and Feather C-shuffle quad-paired `ds_load_b128` bank phases.
- Hot `mm_fp16` / `FeatherAttn` VALU op rates (full/half/quarter-rate), VOP3b SGPR/VCC carry forwarding and `VA_SDST` holdoff, the separate parallel `TRANS32` pipe + `s_delay_alu TRANS32_DEP_*`, and the physical 4-bank `{A},{B},{C,C+1}` WMMA operand cadence rule replacing the `wmmaHasDistinctMatrixOperands` heuristic.

## Hardware build and functional checks

Build the HIP kernel bundle and host driver:

```bash
./amd/tests/deterministic/gfx1151/launch_epilogue_valu_probe/hip/build.sh
```

Run the tracked timing gate:

```bash
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes launch-epilogue-valu --jobs 32
```

## Silicon findings and implemented hardware mechanisms

All hardware captures were taken on an idle Radeon 8060S (`gpu_busy_percent == 0`, no concurrent `/dev/kfd` workloads) using fixed clocks (`gpu_clock.sh run --target 1500` and `--target 2500`).

### Study 1: Dual-clock CP/MEC launch, 2-SE SPI pacing, and balanced SIMD allocation

- Dual-clock MEC launch & completion overhead (`amd/samples/runner/timingconfig/gfx1151/builder.go`, `amd/timing/cp/`):
  - Uninstrumented `hipEvent` warm empty-kernel sweeps across `grid = 1..2560` and `wg = 32, 128, 256` at both `1500 MHz` (`2655.9 ns` at `gx=1`) and `2500 MHz` (`1903.8 ns` at `gx=1`) algebraically separate off-SCLK doorbell/MEC overhead from SCLK-domain setup/teardown: `900 ns` fixed (`cpLaunchFixedNS = 450 ns`, `cpCompleteFixedNS = 450 ns`) plus `2520` SCLK cycles (`cpLaunchSCLKCycles = 1260`, `cpCompleteSCLKCycles = 1260`), with `cpFloorFixedNS = 0` and `cpFloorSCLKCycles = 0`.
  - This replaces the legacy GCN3 `ConstantKernelOverhead = 3600` default and matches `gx = 1..1280` across both `1500` and `2500 MHz` within `-4.9% .. +4.2%` (`17/18` gated cases. `1` bounded `250 ns` `hipEvent` quantization residual on `s1_empty_2500_w32_g640`).
- 2-SE SPI wave dispatch pacing & SE-grouped WGP topology (`amd/samples/runner/timingconfig/gfx1151/builder.go`, `amd/timing/cp/internal/dispatching/dispatcher.go`):
  - Radeon 8060S has `2` independent Shader Engines (`SE0` = physical `SA0/SA2`, `SE1` = physical `SA1/SA3`), configured via `Alg = "per-die"`, `NumDies = 2`, `WavefrontDispatchCycles = 1`, `WavefrontsPerDispatchPeriod = 1`, and `MinWorkGroupDispatchCycles = 2`.
  - Each SE dispatches at `1 wave/SCLK cy` with a `2 cy/WG` floor, producing `1.0 cy/WG` (`wg=32`), `2.0 cy/WG` (`wg=128`), `4.0 cy/WG` (`wg=256`), and `8.0 cy/WG` (`wg=512`), and exact warm intra-WGP wave launch skew `dt = 40 cy` (`wg=128`) and `dt = 80 cy` (`wg=256`).
  - Per-wave `LaunchReadyAt` (`amd/timing/cu/scheduler.go`) paces wave startup inside the WGP without stalling already-launched waves.
- Balanced RDNA 3.5 SIMD wave-slot allocation (`amd/timing/cp/internal/resource/curesourceimpl.go`):
  - Workgroups allocate wave slots evenly across all 4 SIMDs of the WGP, reproducing exact silicon `HW_ID1` wave-slot distributions (`[0, 1]` for `g40 w128`, `[0, 1, 2, 3]` for `g40 w256`).

### Study 2: Multi-WG co-residency and `s_sendmsg(MSG_DEALLOC_VGPRS)` early VGPR release

- Multi-WG co-residency (`1..4` WGs/WGP, `16..64 KiB` LDS/WG):
  - Tested `grid = 20, 40, 60, 80` with `16, 32, 48, 64 KiB` LDS/WG running independent `v_wmma` + `s_barrier` loops with `buffer_gl0_inv`.
  - The model reproduces exact residency slot ceilings (`slots=[0]`, `[0,1]`, `[0,1,2]`, `[0,1,2,3]` for `16/32 KiB`, capped at 2 WGs/WGP `slots=[0,1]` for `48/64 KiB`), `SQ_BUSY_CYCLES` within `0.0% .. -6.1%` on all `16/16` cases (`0` BUSY residuals after `ExeUnitSpecial` non-LFSR arbitration and `fairconn`), and `SQ_WAIT_BARRIER` within `0.0% .. 5.3%` (`4` bounded `11.1%..14.0%` hardware SQG LFSR arrival-jitter residuals).
- `s_sendmsg(MSG_DEALLOC_VGPRS)` early VGPR release (`amd/timing/cu/scheduler.go`, `amd/timing/cu/cu.go`, `amd/timing/cp/internal/dispatching/dispatcher.go`, `amd/timing/cp/internal/resource/curesourceimpl.go`):
  - Wired `s_sendmsg(0x03)` (`MSG_DEALLOC_VGPRS`) end-to-end from CU instruction execution to CP resource management (`FreeWaveVGPRs`, checkpoint-serializable via `VGPRDeallocated`).
  - Waves release their VGPR masks immediately upon `MSG_DEALLOC_VGPRS` while keeping wave slots, LDS/SGPR ownership, and `s_endpgm` implicit `vscnt(0)` store-ack drain intact until all `OutstandingVectorMemStore` acknowledgements complete.
  - All `5` Study 2B cases pass `SQ_BUSY_CYCLES <= 15%` (`-7.1% .. +14.2%`), and on `256`-VGPR (`s2b_on_g40_s16` and `s2b_lds32_on_g40_s16`), early VGPR release cuts the `WG0 -> WG1` launch gap by `> 4100` / `> 5800` cycles and unlocks balanced `slots=[0..7]` co-residency while `v192` co-resides directly.

### Study 3: Sub-dword epilogue LDS (`ds_store_b16` / `ds_store_b16_d16_hi`) and C-shuffle `ds_load_b128`

- Native 2-byte alignment, sub-dword coalescing, and unaligned odd-byte RMW (`amd/timing/cu/rdna35lds.go`):
  - Silicon verified that `ds_store_b16` and `ds_store_b16_d16_hi` have 2-byte native alignment: `m0` (`2*lane`, even/odd halves of the same 32-bit bank word coalesced into one write), `m1` (`4*lane`), `m2` (`4*lane+2` odd halfword), and `m3` (2-byte checkerboard) all measure `55.00 cy` isolated (`ACT=1`, `CONF=0`).
  - `m4` (`128*lane`, 32-way bank conflict) measures `86.00 cy` (`ACT=32`, `CONF=31`).
  - `m5` (`4*lane+1`, odd-byte unaligned store) takes the 32-cycle serialized sub-word RMW path (`86.00 cy`, `ACT=32`, `CONF=0`, gated via `LDSMetrics.unaligned_stall`).
  - Every isolated latency case (`12/12`), every conflicted burst (`m4`, `6/6`), and every multi-wave `0x0f`/`0xff` burst (`10/10`) matches hardware within `0.0% .. 1.4%` with exact `SQC_LDS_IDX_ACTIVE` and `SQC_LDS_BANK_CONFLICT`.
- Quad-paired `ds_load_b128` / `ds_load_b96` bank phases (`amd/timing/cu/rdna35lds.go`):
  - Wide `b128`/`b96` LDS loads issue across 4 stride-8 lane groups (`lanes 0..7`, `8..15`, `16..23`, `24..31`) rather than 16-lane half-waves, eliminating false cross-quad bank conflicts in Feather `mm_fp16`'s C-shuffle epilogue.
  - C-shuffle epilogue kernels (`m0/m1/m2` across `0x01/0x05/0x0f/0xff`) match hardware to `-0.0% .. +2.0%` on `11/12` cases (with exact `ACT=12/24/48/96` and `CONF=0`), leaving `1` bounded `+5.8%` residual (`s3_cshuffle_m1_0x0f`).

### Study 4A: Hot `mm_fp16` / `FeatherAttn` VALU/SALU/SFPU rates, `TRANS32`, and `v_cmpx_*`

- Instruction issue rates, `TRANS32`, half-rate SALU/SFPU, and `v_cmpx_*` (`amd/timing/cu/valu_timing.go`, `amd/timing/cu/scalarunit.go`, `amd/timing/cu/scoreboard.go`, `amd/timing/cu/simdunit.go`, `amd/timing/cu/scheduler_timing.go`):
  - Full-rate (`1 cy`): `v_fma_f32`, `v_fmaak_f32`, `v_fmamk_f32`, `v_cvt_f16_f32` (including True16 `.l/.h` pairs, `op34`), `v_cvt_f32_f16`, `v_cvt_pk_rtz_f16_f32`, `v_pk_add_f16`, `v_xor3_b32`, `v_add_co_u32`, `v_add_co_ci_u32`.
  - Half-rate (`2 cy`): 64-bit vector shifts (`v_lshlrev_b64`, `v_lshrrev_b64`, `v_ashrrev_i64`) and 64-bit vector compares (`v_cmp_gt_i64`, `op42`).
  - Quarter-rate (`4 cy` on VALU): integer multiplies (`v_mul_lo_u32`, `v_mul_hi_u32`, `v_mad_u64_u32`).
  - Separate parallel quarter-rate `TRANS32` pipe (`v_rcp_f32`, `v_exp_f32`, `v_rsq_f32`, `v_log_f32`, `v_sqrt_f32`, `v_sin_f32`, `v_cos_f32`): per-SIMD `TransFIFO` (`depth = 4`), `10`-cycle raw latency, concurrent execution alongside VALU, and `s_delay_alu` `TRANS32_DEP_1..3` (`depCode = 5..7`, gated via `WavefrontState.delay_alu_wait` on `op0/op2/op5/op32/op33`).
  - Half-rate integer SALU multiply (`s_mul_i32`, `s_mul_hi_u32`: `2 cy/op`, `3 cy` RAW, does not write SCC, `op35..38`, `op46..47`) and pipelined `WriteSFPU` (`s_mul_f32`, `s_cvt_f32_u32`, `s_cvt_u32_f32`: `1 cy/op`, `4 cy` RAW, `op39..41`).
  - `v_cmpx_*` EXEC hazards (`op43..44`) and non-EXEC-writing `s_cbranch_execz` (`op45`): decoded all RDNA 3.5 `v_cmpx_*_{i32,u32}_e32` opcodes in `decodetable_rdna35.go` and generalized `aluvopc.go`. `v_cmpx_*` writes EXEC (not VCC) and arms `EXECVALUUntil` + `EXECBusyUntil`.
  - Across `98` Study 4A cases (`op0..47`), `97/98` pass within gate limits (most `0.00 cy/op` exact), leaving `1` documented `0xff` phase residual (`s4a_op26_0xff`).
- Functional emulator & disassembler additions (`amd/emu/gcn3/`, `amd/insts/`):
  - Implemented and unit-tested `v_cvt_f32_f16`, `v_cvt_pk_rtz_f16_f32`, `v_fmaak_f32`, `v_fmamk_f32`, `v_fma_f32`, `v_xor3_b32`, `v_add_co_ci_u32_e32`, `v_dual_fmaak_f32`, `v_dual_fmamk_f32`, `s_mul_hi_u32`, and `v_cmpx_*_{i32,u32}_e32`.

### Study 4B, 4C, and 4D: WMMA 4-bank cadence, SMEM `s_clause`, and barrier + `buffer_gl0_inv`

- Study 4B (`20/20` cells, `0` residuals): replaced the prior `wmmaHasDistinctMatrixOperands` heuristic in `amd/timing/cu/simdunit.go` with the silicon-verified 4-bank `{A},{B},{C,C+1}` VGPR operand-port conflict model (`32/33/34` cy across all 10 layouts at `0x01` and `0x11`, within `0.00% .. 2.57%`).
- Study 4C (`6/6` cells, `0` residuals): `s_clause` on `s_load_b128` (`0x01`/`0x11`/`0xff`) matches silicon within `-1.6% .. +0.5%`, confirming `ExeUnitSpecial` does not consume arbiter LFSR state and SMEM clauses keep sibling SALU unblocked while breaking on I-cache misses.
- Study 4D (`4/4` cells + `2` invariants, `0` residuals): multi-wave `s_barrier` + `buffer_gl0_inv` + `global_load_b128` (`w32`/`w256`) matches within `-7.0% .. -0.9%` with exact `L1VCache read-miss` (`0 -> 4/32`) and `GL1 read-hit` (`0 -> 4/32`) deltas and `inv1 - inv0 = +55/+56 cy` (`>= +45 cy`).

### Five silicon-proven RDNA 3.5 interlock fixes (uncovered across prior gates)

Targeted bare-metal silicon probes (`probe_va_ssrc`, `probe_sgetreg{2,3}`, `probe_sa_valu`, `probe_exec_vmem`) resolved five previously cancelling interlock bugs across `amd/timing/cu/`:
- VOP3b non-VCC `SDst` (including `null`) arms `VA_SDST` (`+18` cy): `instWritesNonVCCSDst` (`scheduler.go`) arms `VALUToScalarNotBefore` and `DepCtrVaSdstReady` whenever a VALU writes a non-VCC SGPR or VOP3b `null` carry-out (`v_add_co_ci_u32_e64 null`, `v_mad_u64_u32 null`).
- `s_waitcnt_depctr depctr_va_vdst(0)` waits on `VA_VDSTNotBefore`: `evalSWaitCntDepCtr` (`scheduler_timing.go`) drains the real `VA_VDSTNotBefore` / `AnyVGPRBusy` / `waveWMMAPipeWritebackReady` deadline instead of sleeping an unconditional 12 cycles when `VA_VDST` has already drained.
- `s_getreg_b32` drains `VA_VDST` (`+16` cy) and SALU (`+8` non-SCC / `+10` SCC): wired in `scheduler.go`, `issuearbiter.go`, and `wavefrontstatetracker.go` (`GetregNotBefore`).
- VALU VCC carry-in drains `SA_SDST` (`+8` cy): `rdna35VALUVCCHazardWait` (`scoreboard.go`) waits on `SALUSMEMUntil` when a VALU consumes `VCC` (e.g., `v_add_co_ci_u32`).
- SALU writing `EXEC` stalls `VALU`/`VMEM`/`LDS` by `+8` cy: `Scoreboard.EXECVALUUntil` (`scoreboard.go`) set in `MarkSGPRVALUHazard` and checked by `hasSGPRVALUHazard` / `hazardOnlyFromVALUVGPR`.
- Additionally, aligned `compare_load_use.py` to compare apples-to-apples in-kernel `s_getreg_b32` (`wave*: cycles`) against `references/load_use.json` at single-WGP `1600 MHz` FCLK (confirming on silicon that `SQ_BUSY_CYCLES` includes the `+36.04` cy untimed loop header and matches simulator `total_wave_cycles` to `-0.66%`), passing `load-use` `88/88` cells (`-0.09% .. -3.58%`).

## Validation results

- `launch-epilogue-valu` timing gate: `219` cases across Studies 1-4 (including 4C SMEM clause and 4D barrier + `buffer_gl0_inv`), `17` documented bounded residuals, `0` failures (`0` residuals on Study 2A BUSY, Study 2B, Study 4B, Study 4C, and Study 4D).
- Repository build, `golangci-lint` (`0` issues), architecture/unit/checkpoint tests, all 9 Phase 1 timing gates (see `amd/tests/deterministic/gfx1151/timing_gates/README.md`), and anchored Feather matrices (`mm_fp16`, `scaled_mm`) all PASS.

### Documented bounded residuals (`launch-epilogue-valu`, 17 of 219 cases)

- Study 1A (`1`): `s1_empty_2500_w32_g640` (`-11.8%`, single `250 ns` `hipEvent` quantization step. `gx=1280` right after matches `-4.9%`).
- Study 2A (`4`): `SQ_WAIT_BARRIER` cells (`11.1%..14.0%`: `s2a_lds16_g40`, `s2a_lds32_g60`, `s2a_lds48_g40`, `s2a_lds48_g80`) where silicon varies across identical runs due to SQG LFSR arrival jitter (`0` BUSY residuals).
- Study 3 (`11`): `10` single-SIMD 16x `ds_store_b16`/`d16_hi` unconflicted bursts (`44` vs `40` cy, `+9.9%..+10.1%` with exact `ACT`/`CONF`, while multi-wave `0x0f`/`0xff` and conflicted `m4` match `0.0%..1.4%`), plus `1` C-shuffle case (`s3_cshuffle_m1_0x0f` `+5.8%`, exact `ACT=48`, `CONF=0`).
- Study 4A (`1`): `s4a_op26_0xff` (`v_mad_u64_u32`, `-2.06 cy/op`), dual-wave same-SIMD phase transient (single-wave `0x01` baseline is `+0.00 cy/op` exact).
