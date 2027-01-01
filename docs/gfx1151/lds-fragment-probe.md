# LDS Two-Partition, WMMA Fragment, and Barrier Microkernel Results

## Status

Complete. The unified `-gpu gfx1151` timing model passes the tracked LDS timing gate with zero cycle/PMC failures (420 cycle cells, 1611 PMC checks, 15 focused Study 2/4 gates, and 4 transparently documented hardware-proven residuals). All earlier phenomenological barrier/FIFO shortcuts (dynamic queue resizing by active SIMD count, `7 + activeSIMDs` barrier scaling, peer `NextInst()` peeking, and tracker-side wait-counter relabeling) have been replaced with fixed-capacity, hardware-backed RDNA 3.5 mechanisms and silicon-measured primitives.

## Purpose

Both the `mm_fp16` GEMM milestone and the `FeatherAttn` bf16 forward are gated by WGP LDS fragment bandwidth and barrier synchronization rather than raw arithmetic. `FeatherAttn` drops from about 54 TFLOPS register-only WMMA to about 40 TFLOPS under the LDS-fed ceiling, and LDS row-pitch misalignment collapses bandwidth from about 234 GB/s to 46 GB/s. This probe isolates LDS and `s_barrier` behavior with zero steady-state global-memory traffic.

## RDNA 3.5 LDS and barrier architecture

- Physical WGP LDS organization: 128 KiB per WGP split into two 64 KiB halves, each with 32 banks of 512 x 32-bit two-port 1R/1W RAMs. CU-mode workgroups occupy one 64 KiB half and its two SIMDs (`0/2` or `1/3`). WGP-mode workgroups span all four SIMDs (`0, 2, 1, 3`) and share one contiguous allocation.
- Wave32 indexed LDS instructions: `ds_load_b32/b64/b96/b128`, `ds_store_b32/b64/b96/b128`, `ds_load_2addr_b32/b64`, `ds_store_2addr_b32/b64`, and the `stride64` forms. `LGKMcnt` increments on issue and decrements on completion in wave order.
- `s_barrier` holds every live wave in a multi-wave workgroup until all remaining live waves arrive. Terminating waves satisfy their slot. Single-wave workgroups bypass `s_barrier` as `s_nop`.

## Hardware measurement results

All measurements used an idle GPU at fixed 1500 MHz SCLK. Steady-state slopes used `M(1024) - M(256)` unless noted. 20-bit shader-cycle wraps are unwrapped modulo `2^20` in the gate comparator.

### Latency, phases, and bank conflicts

- Single-wave conflict-free LDS latency: `b32 = 53` cycles (`wait = 29.3`, ATT `30`), `b64 = 55` (`31.0`, ATT `32`), `b128 = 59` (`35.0`, ATT `36`). Stores add 2 cycles (`55/57/61`).
- Phase geometry: 8-lane phases for `b96/b128` (`SQC_LDS_IDX_ACTIVE = 4`), 16-lane for `b64` (`2`), and 32-lane for `b32` (`1`). Within-phase broadcast coalesces for loads. Stores count every lane. Partial-EXEC instructions still retire every width-determined phase.
- Misaligned `b32/b64/b128` serialize all 32 lanes (`ActiveCycles = 32`, bank conflicts collapse to 0). `SQ_LDS_UNALIGNED_STALL = 32 - phases` gives `31/30/28`. Measured latencies: `b32` load 84 / store 117, `b64` load 85 / store 118 (`store +4` dword-aligned 87), `b128` load 87 / store 89, and misaligned sub-dword store 120. Conflicting plus misaligned `b128` collapses to the same 87/89 latency.
- Two-partition scaling: a 40-workgroup conflict sweep gives `g40_wgp_s64_mff = 254.00` vs `g40_cu_s64_mff = 127.96`, an exact 2x CU-half throughput split. A 48 KiB WGP workgroup packs contiguously in the low partition (`240..257` WGP vs `128` CU slope), so no WGP placement change was needed.
- WMMA fragment pitch sweep reproduces the good-pitch cliff: `p144/p272 = 61.0` (`depth-1 = 55.5`) vs `p128/p136/p148/p256/p276/p72 = 117.0` (`83.5`). `wmma1_d0 p144 = 95.0` vs `d1 = 61.75`. `mffff = 140.1 / 134.3`.

### Bursts, return cadence, and two-level two-CU FIFOs

- `b128` load bursts alternate `+4/+8` returns (`58, 62, 70, 74, 82, 86, 94, 98` for `N=8, K=7..0`), matching a Wave64-paired LDS-to-VGPR return bus shared per CU (`18`-cycle VGPR commit tail after bank service, `RDNA35LDSReturnCycles = 29` total). `b64` uses `+2`, `b32` uses `+1`, and `b128` stores use uniform `+5` (`59..94`), matching `SQ_INST_CYCLES_LDS = 5` (`1 + bytes/4 * count`).
- Burst sweeps over `N = 8, 12, 16`, workgroup blocks `32, 128, 256, 512`, conflict-free vs 4-way conflicting accesses, and ATT timelines (`burst_st_n12/n16_b32`, `conf_st_n16_b32`, `confblock_ld_n16_b128`) separate fixed per-SIMD front-end buffers from per-CU bank queues (no dynamic resizing by active wave or SIMD count):
  - Load path: per-SIMD 8-entry front-end load FIFO (`rdna35LDSLoadFrontDepth = 8`), per-CU 72-phase / 22-command bank-read queue (`rdna35LDSLoadCUBankPhaseDepth = 72`, `rdna35LDSLoadCUBankCmdDepth = 22`. `4x8` front + `2x18` bank = `68` `b128` loads WGP-wide), `10`-cycle front-end issue-to-bank pipeline (`rdna35LDSLoadFrontPipeCycles = 10`), 2-command sibling-SIMD admission bursts per CU (`rdna35LDSLoadCUBurstLen = 2`), and Wave64-granularity (`8`-phase = 2 Wave32 `b128`) credit returns (`rdna35LDSLoadWave64ReleaseUnit = 8`) arriving `11` cycles after phase-0 bank dequeue (`rdna35LDSLoadCreditReturnCycles = 11`).
  - Store path: per-SIMD 9-entry front-end store-data send buffer (`rdna35LDSStoreSendDepth = 9`), 10-credit per-SIMD store-send window (`rdna35LDSStoreCreditDepth = 10`) with a `9`-cycle release hold (`rdna35LDSStoreSendHoldCycles = 9`. `burst_st_n12_b32` issues `#1..#10` back-to-back and `#11` at `dt = 1 + 5 + 9 = 15`), `16`-cycle store front-end pipe (`rdna35LDSStoreFrontPipeCycles = 16`), 14-entry per-SIMD total in-flight store limit (`rdna35LDSStorePerSIMDDepth = 14`. `conf_st_n16_b32` stalls `#15/#16` at 38/54), and per-CU 20-phase bank-write queue (`rdna35LDSStoreCUBankPhaseDepth = 20` = 5 `b128` stores/CU).
  - Conflict block `b128` load ATT (`confblock_ld_n16_b128`): steady wave0 issues the first 12 loads on consecutive cycles, then issues pairs at offsets 68/69 and 132/134 with a 1024-cycle loop period. Paired SIMD2 is phase-offset by about 128 cycles, and conflict block stores repeat at 768 cycles (n12) and 1024 cycles (n16). `SQ_WAIT_INST_LDS` at `barrier_pc` is 4 total in WGP mode and 2 in CU mode.

### 1R/1W bank ports and clean read/write probe

- The hoisted branch-free probe keeps `SQ_INSTS_ALL = 6/wave` and compares same-bank (`+2048`) vs disjoint-bank (`+64`) peers across `0x03`, `0x05`, and `0x11`.
- Same-bank and disjoint-bank read/write peers both match single-wave latency (`rwclean` `b32` 54-55, `b128` 59-62. `rw2` `b32` ~56, `b128` ~62). Hardware does not add extra serialization for concurrent same-bank read and write across the 1R/1W ports.
- Partial-EXEC `rw2` variants (`activeLanes = 2, 16, 32`) keep the same latency, confirming inactive EXEC lanes do not remove width-determined transfer phases.

### Interlocks and same-SIMD WMMA/DS VGPR-port contention

- Same-wave VALU/VOPD producer -> DS issue spacing is 16 cycles. WMMA producer -> DS waits for completion plus 18 cycles (51 cycles in ATT).
- Same-wave DS load -> VALU/WMMA spacing is about 7 cycles (6 idle cycles). DS store -> VALU spacing is `6 + send occupancy` (`b32` 8, `b64` 9, `b128` 11 cycles).
- Cross-wave VALU/VOPD peers have negligible effect, supporting per-wave `VA_VDST`/`VM_VSRC` rather than cross-SIMD holds.
- Direct same-SIMD peer-wave probing (`wave 0` running 4x `v_wmma`, `wave 4` on the same SIMD issuing DS ops) measures `none = 34.00`, `1x ds_load_b128 = 34.00`, `4x ds_load_b128 = 34.33 (+0.33)`, `8x ds_load_b128 (nowait) = 34.36 (+0.36)`, and `4x ds_store_b128 = 34.19 (+0.19)` cycles/WMMA. Pure phase-swept isolation and the priority-preserving contiguous `[Start+8, Start+13)` VGPR-port arbitration model (zero peer deferral) are closed in `wmma-hazard-and-vgpr-probe.md`.

### Front-end scalar bypass and `s_delay_alu` branch-target proofs

- Bare-metal scalar-to-branch separation probes (`s_add/s_mov` writing SGPR `r`, followed by `K` non-SALU instructions `v_add`/`s_nop`, then `s_cmp r, 0` -> `s_cbranch_scc0`) proved a 5-cycle RDNA 3.5 SALU SGPR forwarding window to branch:
  - `K = 0..3` (`age = 1..4`): branch resolves at `producer + 11` (`s_cmp` executes at `producer + 4` with `7`-cycle execute-to-branch latency, bypassing the 2-cycle SGPR register-file read).
  - `K = 4` (`age = 5`): branch resolves at `s_cmp + 7` (`22.00` without `s_delay_alu`, `23.00` with `s_delay_alu` at branch target, matching `s1_filler_f4 = 23.00`).
  - `K >= 5` (`age >= 6`) or non-SALU / no SGPR RAW dependency: branch reads the SGPR file (`s_cmp + 9`, causing the exact `+3`-cycle step from `K = 4 -> K = 5`, `22 -> 25`).
  - Trailing non-SCC SALU ops (`s_mov_b32`) after `s_cmp` push pending branch resolution by `+1` cycle each (`cmp_branch_f1..f8 = 22..29`). Unrelated `s_mov` fillers before `s_cmp` stay at `+9`, disproving SALU clock-gating.
- ISA §5.7 `s_delay_alu` co-issues in 0 cycles after non-branch instructions and occupies 1 issue cycle when it is the target of a taken branch.

### Barriers, clean reference re-capture, and ATT caveats

- Pure synchronized barrier slopes: WGP `m01 = 22` (single-wave bypass), `m03/m05 = 34`, `m07 = 35`, `m0f = 36`, `m11 = 40`, `mff = 43`, `mffff = 54`.
- Producer-consumer barrier slopes: `barrier_pc_m0f = 145`, `barrier_pc_mff = 177`, `barrier_pc_m0f_cu = 155`.
- Skewed arrival slopes: `skew16_m03 = 63`, `skew16_m0f = 64`, `skew16_mff = 85.2`, `skew64_m03 = 123`, `skew64_m0f = 124`, `skew64_mff = 194.6`.
- Pure CU-mode isolation (CU binary `lds_fragment_probe_cu`, block 256): `m03_cu = 34`, `m0f_cu = 41`, `mff_cu = 50`, `m01_cu = 33` (one active wave in an 8-wave block). `m03_cu` equals WGP `m03`, and `m0f_cu` equals WGP `m0f` plus 5 cycles for 2-waves/SIMD contention. CU mode adds no intrinsic release delay beyond participating-SIMD topology.
- Direct ATT + PMC observations:
  - Simultaneous release (zero post-release stagger): co-resident waves wake on the same cycle and immediately contend 1/cycle on the next instruction (`SQ_WAIT_INST_SCA = activeSIMDs * W*(W-1)/2`: `0` m0f, `1` m11, `4` mff, `24` mffff, `4` pc_mff, `2` pc_m0f_cu. `SQ_WAIT_INST_LDS = 4` on `pc_mff`, `2` on `pc_m0f_cu`).
  - Shared 1-arrival/cycle WGP barrier controller + per-SIMD `s_barrier` admission occupancy (`8` cycles + controller backpressure): reproduces both the `m03/m05 = 34`, `m07 = 35`, `m0f = 36` arrival-serialization ladder and `SQ_WAIT_INST_ANY` (`27.2` mff, `100.3` mffff), while dropping barrier admission stalls to `0` when LDS completions stagger arrivals (`pc_mff`: `SQ_WAIT_INST_ANY = 8 = 4 SCA + 4 LDS`).
  - Co-resident branch-redirect IFETCH serialization: `SQ_WAIT_IFETCH` rises from `5.0/wave` (1 wave/SIMD) to `5.7-5.85/wave` (2 waves/SIMD) and `7.80/wave` on `mffff`.
  - Skewed VALU collision (`barrier_skew16_mff`): odd waves `{1,5}` on SIMD 2 and `{3,7}` on SIMD 3 collide on the single VALU pipe (`SQ_WAIT_INST_ANY = 67.61` = `51.88` VALU + `4.00` SCA + `11.73` barrier admission).
  - Reference hygiene fix: earlier `barrier_m03` and `barrier_m05` rows in `references/lds_fragment.json` were corrupted by cold/prologue jitter (spurious `SQ_WAIT_CNT_LGKM = -2.48 / +3.43` and `SQ_WAIT_ANY = 54.15 / 52.09` despite zero `s_waitcnt` in the loop and `SQ_WAVE_CYCLES - SQ_INSTS_ALL = 58.00`). Verified idle-GPU warm (`--warmup 4`) re-captures replaced those two entries (`barrier_m03`: `busy=34.0005, wave=68.0027, wany=58.0027, lgkm=0.0034`. `barrier_m05`: `busy=34.00, wave=68.02, wany=58.02, lgkm=-0.0016`, matching model `58.00` / `0.00`).
  - `rocprof-trace-decoder` ATT caveat: on single-wave (`--grid-x 1`) captures, `rocprof-trace-decoder` can drift against in-wave `clock64()` (e.g. `s1_filler_f8` ATT `getreg_diff = 732` = `22`/iter vs `clock64() = 794` = `24`/iter. `n1k3` ATT `824` = `25`/iter vs `clock64() = 727` = `22`/iter). Always cross-check ATT cycle totals against `HW_REG_SHADER_CYCLES` and PMCs.

## Implemented timing model

The model uses the unified `-gpu gfx1151` path with no kernel-class switches, no dynamic queue resizing by active wave/SIMD count, no peer `NextInst()` peeking, and a strictly read-only `WavefrontStateTracker`.

### Functional and timing DS semantics

`amd/insts/lds_semantics.go` shares narrow load/store semantics between the emulator and timing unit: `ds_load_u8/i8/u16/i16` sign/zero-extend to 16 bits. `*_d16` writes `VDST[15:0]` preserving `VDST[31:16]`. `*_d16_hi` writes `VDST[31:16]` preserving `VDST[15:0]`. `ds_store_b8_d16_hi` reads `DATA[23:16]`. `ds_store_b16_d16_hi` reads `DATA[31:16]`. This fixes timing-mode `mm_fp16` output corruption.

### Two-level, two-CU LDS unit

`amd/timing/cu/rdna35ldsunit.go` models the fixed-capacity two-level, two-CU LDS pipeline across the two 32-bank partitions (`1R/1W` ports) with plain checkpoint-serializable state (`RDNA35LDSState`):
- Front-end buffers & same-CU bus sharing: each SIMD has an 8-entry load front-end FIFO (`rdna35LDSLoadFrontDepth = 8`), a 9-entry store-data send buffer (`rdna35LDSStoreSendDepth = 9`), a 10-credit store-send window (`rdna35LDSStoreCreditDepth = 10`, `rdna35LDSStoreSendHoldCycles = 9`), and a 14-entry per-SIMD total in-flight store limit (`rdna35LDSStorePerSIMDDepth = 14`). Sibling SIMDs on each CU (`{0,2}` on CU 0, `{1,3}` on CU 1) share one store-data send bus (`CUStoreActive[cu]`, draining at `1 + bytes/4 * count` cycles and pausing same-CU load admission while active) and admit loads in 2-command bursts (`rdna35LDSLoadCUBurstLen = 2`) into per-CU bank queues (`rdna35LDSLoadCUBankPhaseDepth = 72`, `rdna35LDSLoadCUBankCmdDepth = 22`, `rdna35LDSStoreCUBankPhaseDepth = 20`) with `10`-cycle load / `16`-cycle store front-end pipes. Backpressure at issue is naturally attributed to `issue_wait_lds`.
- Two-CU bank-port arbitration & Wave64 credit return: each bank partition's read/write port runs 1-cycle bank rounds, alternating 1:1 between CU 0 and CU 1 on contention (`NextCU`) and keeping priority on the active CU when uncontended so arriving peers de-phase naturally. Phase-0 load dequeue accumulates Wave64-granularity (`8`-phase) credit returns delivered to the CU front-end after `11` cycles (`rdna35LDSLoadCreditReturnCycles = 11`).
- Wave64-paired return bus & `s_waitcnt` visibility: each CU shares a paired LDS-to-VGPR return bus (`CUReturnFree[cu]`, `CUReturnPairPhases[cu]`) producing the measured alternating `+4/+8` `b128` spacing plus the `18`-cycle VGPR commit tail (`RDNA35LDSReturnCycles = 29`, `RDNA35LDSStoreExtraCycles = 2`, misaligned sub-dword store `+31`). Completed LDS returns set `LDSReturnVisibleAt = nowCycle + 1` so `s_waitcnt lgkmcnt` retires cleanly one cycle after return (matching hardware and preserving `s3_frag_ld_d1_p144_m33` double-buffered PHI-copy visibility).
- Metrics mirror hardware `SQ_INSTS_LDS`, `SQ_INST_CYCLES_LDS`, `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, and `SQ_LDS_UNALIGNED_STALL`.

### Per-wave Stage-1 interlocks and front-end scalar/branch mechanisms

- `VA_VDSTNotBefore`: armed by ordinary VALU/VOPD at `now + 16`, WMMA at `completion + 18`. Blocks the wave's next DS in Stage 1 (`stage1_wait`).
- `VM_VSRCNotBefore`: armed by DS issue at `now + 6 + sendCycles` (`1` load, `1 + bytes/4 * count` store). Blocks the next VALU/WMMA in Stage 1.
- RDNA 3.5 SALU SGPR forwarding to branch (`Scoreboard.SGPRSALUForwardUntil`, `rdna35SALUForwardWindow = 6`, `rdna35SALUForwardReady = 4`, `rdna35SALURegFileReadGap = 2`): SCC-writing SALU ops reading an SGPR written `1..5` cycles earlier by an SALU op bypass the 2-cycle SGPR register-file read (`exec + 7` vs `exec + 9`), and trailing non-SCC SALU ops push pending `SCCBranchNotBefore` by `+1` cycle.
- ISA §5.7 `s_delay_alu`: 0-cycle co-issue after non-branch instructions (`LastIssuedExeUnit != ExeUnitBranch`), 1-cycle issue at branch targets (`LastIssuedExeUnit == ExeUnitBranch`). `BranchUnit.runFastRDNA35()` retires RDNA 3.5 branches on the 1-cycle path.
- Stage-1 scoreboard/SCC/VCC/EXEC holds are classified as `stage1_wait`. `issue_wait_{valu,lds,scalar,special,...}` are reserved for true Stage-2 resource/FIFO/pipe contention. `compare_lds_fragment.py` includes `special_delay_alu`, `special_clause`, `special_setprio`, and `special_buffer_gl0_inv` in executed cycles for `model_wait_any`.

### Shared WGP barrier controller and redirect serialization

- Multi-wave `s_barrier` charges `rdna35BarrierAdmissionCycles = 8` on the issuing SIMD, executes its active stage (`RDNA35LDSBarrierActiveCycles = 5`, counting 1 issue cycle matching `SQ_INSTS_ALL`), and logs wave arrival at 1 arrival/cycle in the shared WGP barrier controller (`BarrierCtrlFreeUntil`), feeding backpressure (`ack = ctrl + 1`) to `BarrierFreeUntil[simd]`. Once the last live wave's arrival clears the controller, all waiting waves wake simultaneously after `RDNA35LDSBarrierReleaseCycles` (`11` cycles).
- Taken-branch redirects reserve a shared per-SIMD front-buffer port for 3 cycles (`rdna35BranchRedirectPortCycles`) and charge the measured redirect bubble, producing co-resident `SQ_WAIT_IFETCH` contention.
- `SchedulerPopulationTracker.CUBusyWaveCycles` counts `WfAtBarrier` waves. `SQ_BUSY_CYCLES`, `SQ_WAIT_ANY`, `SQ_WAIT_INST_ANY`, `SQ_WAIT_IFETCH`, `SQ_WAIT_INST_SCA`, and `SQ_WAIT_INST_VALU` are gated across all tracked PMC tags.

## Validation

- `go build ./...`, `go test ./internal/architecture`, and `go test -count=1 ./amd/insts ./amd/emu/gcn3 ./amd/timing/cu ./amd/timing/cp/internal/resource ./amd/arch ./amd/emu ./amd/samples/runner/timingconfig/...` pass.
- `golangci-lint run ./... --timeout=10m` passes.
- Functional matrices `./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored` and `scaled_mm anchored` pass bit-for-bit against the hardware oracle.
- Centralized gates `./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes lds,wmma,load-use,issue-scale,wmma-hazard,load-wmma` pass:
  - LDS: 420 cycle cells, 1611 PMC checks, and 15 focused Study 2/4 gates, 0 failures, 4 documented hardware-proven residuals.
  - Gate results for other probes: `wmma-dualwave-scheduler.md`, `load-use-delay-probe.md`, `issue-scale-probe.md`, `wmma-hazard-and-vgpr-probe.md`, and `load-wmma-dualwave-scheduler.md`.
- Regression tests in `amd/timing/cu/rdna35lds_test.go`, `scheduler_timing_test.go`, and `checkpoint_test.go` cover the fixed two-level load/store queues, Wave64 credit return and same-CU read/write bus sharing, paired return bus and `LDSReturnVisibleAt`, two-CU bank arbitration and de-phasing, `s_delay_alu` branch-target 1-cycle issue, 5-cycle SALU SGPR bypass to branch, shared 1-arrival/cycle WGP barrier controller, and full Akita v5 checkpoint round-trip of all new state fields.

## Documented residuals

Four hardware-proven residuals remain tracked transparently in `KNOWN_RESIDUALS` in `amd/tests/deterministic/gfx1151/timing_gates/compare_lds_fragment.py` rather than fitted phenomenologically:
- `CYCLE:s1_filler_f8` (`hw = 24.00`, `md = 22.00`, `-8.3%`): WGP-mode-only pre-loop quirk triggered strictly when `s_mov cnt, reps` + `s_set_inst_prefetch_distance 1` + `1..3` `s_nop 0`s precede the loop. CU-mode `lds_fragment_probe_cu`, ATT, and standalone WGP loops with 0 or `>=4` nops all execute at `22.00` cycles/iter.
- `PMC:s1_burst_w128_ld_n8_k0_b256:SQ_WAIT_INST_LDS` (`hw = 13.00`, `md = 0.00`) and `PMC:s2_confburst_w128_ld_n8_k0_b256:SQ_WAIT_INST_LDS` (`hw = 31.65`, `md = 0.00`): hardware ATT proves three of four SIMDs (`sm0, sm1, sm3`) settle into the 0-stall symmetric basin (`128`/`448`-cycle intra-SIMD wave spacing) while only `sm2` lands in the asymmetric `64`/`384`-cycle basin from an LFSR tie-break draw on iteration 1. Cycle slopes (`256.00/255.93`, `1024/1022`) and `SQ_WAIT_CNT_LGKM` (`1816/1791`, `7960/7902`) pass.
- `PMC:s3_frag_wmma1_d0_p144_mffff:SQ_WAIT_CNT_LGKM` (`hw = 803.83`, `md = 712.00`): 4-SIMD warm ATT captures prove `sm2 = 45.8` and `sm3 = 45.1` cycles/wave/iter match the model (`44.5`), while `sm0 = 54.8` and `sm1 = 59.5` land in a heavier sibling-SIMD LDS queueing basin (`wmma-hazard-and-vgpr-probe.md` disproved LDS-return deferral). Cycle slope passes at `136.0` vs `140.1` (`-2.9%`).

Within-gate items:
- Clean `rw2` reader wave0 remains `-5.27%` inside the 7% gate from probe loop/fetch overhead outside the LDS unit.

## Reproduction commands

```bash
./amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build.sh
./amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build/lds_fragment_probe \
  --kernel lds_probe_barrier_pc_kernel --grid-x 20 --block-x 256 \
  --repeat 16 --mask 0xff --param0 0 --warmup 1 --iters 1

go run ./amd/tests/deterministic/gfx1151/lds_fragment_probe \
  -disable-rtm -arch rdna35 \
  -kernel lds_probe_w128_ld_f0_n1_k0_kernel -repeat-groups 256 \
  -grid-x 1 -wg-x 32 -mask 0x01 -param0 16

./amd/tests/deterministic/gfx1151/run_timing_gates.sh \
  --probes lds,wmma,load-use,issue-scale
```
