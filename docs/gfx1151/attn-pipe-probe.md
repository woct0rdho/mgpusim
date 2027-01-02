# Attention Pipeline Probe

## Status

Complete (Phase 3 pre-validation microkernel preceding `FeatherAttn` bf16 D128 forward validation. Tracked `attn-pipe` timing gate enabled in `amd/tests/deterministic/gfx1151/timing_gates/`).

## Purpose

Exhaustive disassembly of all `8` compiled specializations of `Bf16FwdD128Kernel` (`~/feather-attn/build/.../bf16_fwd_d128_image.o`, `17,755` instructions) and hardware studies in `~/feather-attn/docs/feather_attn_gfx1151_fwd_tensile_plan.md` identified four mechanisms not exercised by `mm_fp16`:
- `TRANS32` (`v_exp_f32`/`v_exp_f16`/`v_rcp_f32`/`v_log_f32`) <-> `WMMA` (`v_wmma_f32_16x16x16_bf16`) pipeline serialization, ordinary `VALU` overlap, and BF16 literal-`0` `Src2` bank-conflict rules.
- Softmax / transpose VALU and cross-lane ops (`v_permlanex16_b32`, `v_readlane_b32`, `v_readfirstlane_b32`, `v_perm_b32`, `v_max3_f32`, `v_add3_u32`, `v_and_or_b32`, `v_or3_b32`, `v_xad_u32`, `v_mov_b16_e64`, VOPD softmax pairs), `v_readlane_b32 -> VALU/SALU` hazards, and multi-wave `WMMA + VALU` scaling across `1, 2, 4, 8` waves/SIMD.
- Attention LDS fragment access: duplicated half-wave `ds_load_b128` across padded (`144/272 B`), XOR-swizzled (`128 B`), unpadded (`128 B`), and misaligned (`136/148 B`) pitches, `ds_store_2addr_b32`, counted `s_waitcnt lgkmcnt(N)` prefetching (`N = 0, 2, 4`), per-wave rotation, and `s_setprio`.
- Epilogue `global_store_d16_hi_b16`: `2 B` high-halfword latency, burst throughput across `1..20` WGPs, `SQ_VMEM_BUS_ACTIVE`, `TCP_REQ_WRITE`, `GL1C_REQ_WRITE`, and `1500` vs `2500 MHz` SCLK invariance.

## Functional and decode closure

Auditing all `17,755` instructions across all `8` `Bf16FwdD128Kernel` specializations closed every decode and emulation gap (`0` decode errors, `101/101` non-scratch emulation tests passing, plus bit-for-bit silicon parity across all four `attn-pipe-probe` kernels):
- Decoder (`amd/insts/decodetable_rdna35.go`, `disassembler.go`): added `s_icache_inv`, `flat_store_b8`/`b16`/`d16_hi_b8`/`d16_hi_b16`, `v_sub_nc_u32_e32`/`v_subrev_nc_u32_e32`, `v_exp_f16_e32`/`e64` (True16 half-select), `v_exp_f32_e64`, `v_max3_f32`, `v_xad_u32`, `v_permlane16_b32`/`v_permlanex16_b32` (`op_sel` `FI`/`BC`), `v_readlane_b32` (SGPR `Dst`), and `v_wmma_f32_16x16x16_bf16` (VOP3P `65`).
- Emulator (`amd/emu/gcn3/`): implemented BF16 `v_wmma_f32_16x16x16_bf16` and inline-constant `Src2 = 0` broadcast, IEEE `WAVE_MODE.IEEE` `amdMaxF32`/`amdMinF32` (non-NaN over qNaN, `+0.0 > -0.0`), `v_exp_f16`/`f32` modifiers+clamp, `v_permlane16`/`x16_b32` Table 31 `FI`/`BC`, EXEC-ignoring `v_readlane_b32`, `v_max3_f32`, `v_xad_u32`, `v_sub_nc_u32`, and sub-dword `flat_store_b8`/`b16`/`d16_hi_b8`/`d16_hi_b16`.
- Timing CU (`amd/timing/cu/`): added `operationWave.LaneCount()` so timing-mode wave32 emulation uses `32` lanes (fixing cross-lane out-of-bounds reads), classified `v_wmma_f32_16x16x16_bf16` in `isWMMAInst`, skipped non-VGPR `Src2 = 0` in `wmmaOperandBankConflicts`, and wired opcodes `36`/`37` (`d16_hi_b8`/`b16`) through `isFLATStore`, `defaultCoalescer`, and `rdna35VMemStoreByteSize`.

## Hardware measurements and silicon-backed mechanisms

Captured on an idle Radeon 8060S (`gpu_busy_percent == 0`, no concurrent `/dev/kfd` processes) at fixed `1500 MHz` (`144` repeat-slope points, `47` dispatch-windowed `rocprofv3` PMC captures, `11` warm ATT traces) and `2500 MHz` (`16` Study 4 points).

### Study 1: `TRANS32` <-> `WMMA` serialization and `VALU` overlap

- Quarter-rate `v_exp_f16`: on gfx1151, `v_exp_f16` runs at the exact same quarter-rate cadence (`4` passes/op, `10`-cycle RAW) as `v_exp_f32` (`50.00` cy/iter indep, `80.00` cy/iter dep, `196.00` cy/iter for `WMMA + 4*v_exp_f16`, identical to `v_exp_f32`), disproving the earlier half-rate assumption.
- BF16 `WMMA` with literal-`0` `Src2`: conflict-free `A=b0, B=b1, C=0` runs at `32.00` cy/WMMA (`s1_m07`), while colliding `A=b0, B=b0, C=0` costs `33.00` cy/WMMA (`s1_m08`).
- `TRANS32` <-> `WMMA` execution-array exclusion with free `VALU` overlap: ATT (`s1_m10`/`m12`/`m18`/`m19`) proves that `TRANS32` issues into the shared 8-entry post-issue vector FIFO (`VALUCredits`) at its 4-cycle Stage-1 port rate (`TransIssueFreeAt = now + 4`, blocking subsequent `TRANS32` and `WMMA` issues for 4 cycles while allowing ordinary `VALU` to issue in parallel). On the back end, `TRANS32` cannot overlap `WMMA` (starts at `WMMAPipeReady + 1`, updating `TransPipeReady = execEnd + 1`, which serializes the next `WMMA`), while ordinary `VALU` overlaps 100% with `TRANS32` (`WMMA + 2*v_exp + 2*v_fma = 41.00` cy == `WMMA + 2*v_exp = 41.00` cy). `slipWMMAPipeFrom` shifts `TransPipeReady` and `TransFIFO` alongside `WMMAPipe`.
- Result: all `41/41` Study 1 cells match silicon within `-4.5% .. +2.6%`, with `18/20` single-wave cells matching at `+0.00%` exact.

### Study 2: Softmax / transpose VALU, `v_readlane` `VA_SDST`, and multi-wave `WMMA + VALU`

- Full-rate ops: `v_permlanex16_b32`, `v_perm_b32`, `v_max3_f32`, `v_add3_u32`, `v_and_or_b32`, `v_or3_b32`, `v_xad_u32`, `v_mov_b16_e64`, and VOPD softmax pairs are all full-rate (`1` cy/op, `5`-cycle RAW).
- Behind-WMMA in-order `VALU -> VALU` RAW: ATT (`s1_m19`, `s2_m16`, `s2_m18`) proves that an ordinary `VALU -> VALU` RAW stall behind an active `WMMA` holds the back-end VALU pipe (delaying subsequent WMMAs), whereas a private `WMMA -> VALU` writeback tail does not stall peer waves (`wmma-hazard` `a2_dep_valu_0_m11`). Implemented via `Scoreboard.VGPRFromWMMA` / `VALUDependencyCycles(allReady, nonWMMAReady)` and `VALUFIFOEntry.PipeEnd`, bringing all `24/24` multi-wave `WMMA + VALU` cells across `1, 2, 4, 8` waves/SIMD within `-5.1% .. +1.6%`.
- `v_readlane_b32 -> VALU` & post-FIFO `VA_SDST`: ATT (`s2_m04`) proves `v_readlane_b32 -> v_xor_b32` incurs a 5-cycle Stage-2 RAW stall (`Scoreboard.SGPRFromVALU`, while keeping 0-cycle VOP3b `*_co_ci_*` `Src2` carry-in bypass) and arms `VA_SDST` (`+18` cy) from post-FIFO `execCycle` (`s2_m04`: HW `58.00` vs model `57.00`, `-1.7%`).

### Study 3: Attention LDS fragment layouts, `ds_store_2addr_b32`, and counted `lgkmcnt(N)`

- Exact zero-change structural match: the calibrated two-partition banked LDS unit reproduces all duplicated half-wave `ds_load_b128` layouts without any tuning:
  - `144 B` padded, `272 B` padded, and XOR-swizzled `128 B`: exact `4` `SQC_LDS_IDX_ACTIVE`, `0` `SQC_LDS_BANK_CONFLICT`, `0.00% .. 0.39%` timing error.
  - `128 B` unpadded (`32` `IDX_ACTIVE`, `28` `BANK_CONFLICT`) and `136/148 B` misaligned (`32` `IDX_ACTIVE`, `0` `BANK_CONFLICT` unaligned replay): exact counters and `-0.58% .. +0.10%` timing error.
  - `ds_store_2addr_b32` (`offset1=36` and `offset1=32`): exact `2` `IDX_ACTIVE`, `0` `BANK_CONFLICT` (two sequential store phases), `-2.5% .. +0.26%` timing error.
  - Counted `s_waitcnt lgkmcnt(0)` vs `lgkmcnt(2)` vs `lgkmcnt(4)`, fragment rotation, and `s_setprio` across `0x01`, `0xff`, `4ws`, and `8ws`: `-3.1% .. +0.39%` timing error (hardware `lgkmcnt(2)` beats `lgkmcnt(0)` `59.0` vs `93.0` cy at `0x01`, exact to `0.00%`).

### Study 4: `global_store_d16_hi_b16` epilogue stores

- Exact counters & SCLK invariance: `SQ_VMEM_BUS_ACTIVE = 3` beats/store (`2` 64b addr + `1` data), `TCP_REQ_WRITE = 1` line/store, and `VMemMetrics.store_bus_cycles = 2` cy/store (`1` 64B sector, half of `global_store_b32`). `vscnt(0)` ack latency (`249.25` HW vs `243.25` model, `-2.4%`) is SCLK-cycle invariant across `1500` and `2500 MHz`, and single-WGP `0x01`/`0xff` bursts match within `-3.0% .. +0.9%`.

## Gate coverage and documented residuals

Tracked in `amd/tests/deterministic/gfx1151/timing_gates/` (`attn-pipe` probe: `93` cases, `40` exact PMC counter checks, `12` directional/structural invariants, `~10 s` on 32 cores, see `timing_gates/README.md`):
- `s2_m01_0x01` (`+1.0 cy/op` / `+20.0%`): tight `8x`-dependent `v_permlanex16_b32` loop (with scalar sources `s20`/`s21`) hits the `valuFIFODepth = 3` front-end cap (required by `lds`/`issue-scale`/`launch-epilogue-valu`) and exposes `VA_SSRC` + 2 cy loop overhead. Interleaved softmax+`WMMA` (`s2_m18`) matches within `-0.2% .. -3.1%` across `1..8` waves/SIMD.
- `s4_1500_m05_g20_0xff` (`-23.8%`), `s4_1500_m07_0xff` (`-10.5%`), and `s4_1500_m07_g20_0xff` (`-11.4%`): `b32` control (`m07`) hits the ideal `256`/`640` cy/iter store-bus and GL2 write-port floor (`~11%` residual matching `cache-hierarchy-bw-probe.md`), while `20`-WGP `m05` adds lockstep 64B partial-line masked-strobe `SQ_VMEM_BUS_STALL` on silicon. Exact `bus_active`/`tcp_w`/`store_bus` counters and directional ranking (`m05 < m04`, `m05 < m07`) hold.
- Full `143`-case sweep note: `s3_m15_w512_4ws` / `8ws` (misaligned `136 B` LDS) match hardware `max` within `+0.5%`, while hardware `mean` dips `~13%` from LFSR wave-phase drift over 64 unaligned iterations.

## Build and reproduction

```bash
bash amd/tests/deterministic/gfx1151/attn_pipe_probe/hip/build.sh
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes attn-pipe --jobs 32
```
