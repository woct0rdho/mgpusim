# gfx1151 WMMA Dual-Wave Scheduler Timing Model

## Purpose

This microkernel isolates wave32 WMMA execution without VMEM or LDS traffic. It calibrates:
- `v_wmma_f32_16x16x16_f16` functional semantics and result latency
- WMMA issue, FIFO buffering, C-reuse, and D-to-A/B writeback
- SIMD and WGP scheduler competition at one to eight waves per SIMD
- VALU/VOPD co-issue with independent WMMA accumulators
- front-end pressure from a repeated WMMA instruction stream

The base kernel executes eight dependent WMMA instructions per repeat group and writes one accumulator value per lane. The independent-accumulator, VALU-ratio, and D-to-A/B probes live in the same HSACO and are selected by `benchmark.cpp` flags.

### Verification and reporting results

The hardware and simulator harnesses verify every output lane. The WMMA probe calls `EnableVerification()` itself. The sample `-verify` flag only updates the wrapper experiment. Emulation and timing launches both pass the output check. `-report-wavefront-state`, `-report-frontend-state`, and `-report-all` collect `WavefrontState`, `FrontendState`, `SchedulerPopulation`, and CPI metrics. The reporter injects CU trackers from an after-initialization hook, so it no longer asks for a CU middleware before the CU exists.

## Hardware baseline at a fixed clock

The APU does not jump to the requested SCLK immediately. These measurements used a fixed 1500 MHz clock, enough per-case warmup to reach steady state, and a recorded SCLK of 1494-1500 MHz. The benchmark used `repeat-groups=65536`, one workgroup, and reports the median of 20 timed launches. It also prints warm and timed SCLK and per-launch min/median/p90/max.

| `wg-x` | Waves/WG | Waves/SIMD | Median ms | Measured SCLK | Cycles/group | Cycles/WMMA/SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4 | 1 | 11.7908 | 1494 | 268.8 | 33.60 |
| 256 | 8 | 2 | 23.3012 | 1500 | 533.3 | 33.33 |
| 512 | 16 | 4 | 46.0948 | 1500 | 1054.7 | 32.96 |
| 1024 | 32 | 8 | 91.7303 | 1500 | 2099.5 | 32.81 |

A low-workload case such as `wg-x=128` needs a longer warmup than a high-workload case to reach the fixed SCLK. With only 50 launches it was still around 1130 MHz and the raw time was not comparable. The reported clock is part of every result.

`grid-x=20` with `wg-x=256`, 20 workgroups of eight waves, had a median of 23.5897 ms at 1500 MHz, 539.9 cycles/group, within about 1.2% of the one-workgroup case. This probe therefore shows no evidence of WGP-wide or cross-WGP WMMA contention. The useful scaling is waves per SIMD, not total waves per WGP.

The aggregate WMMA cost is about 32.8-33.6 cycles per WMMA per SIMD across one to eight waves per SIMD. ATT shows that this is pipe throughput and latency, not a 32-cycle execution occupancy: a WMMA executes in one cycle but waits in a four-entry per-SIMD FIFO. The attention-shaped data's 29-cycle and 113-cycle numbers are per-wave latency at one and four waves, not aggregate throughput.

A wave32 FP16/BF16 `16x16x16` WMMA performs 32 dot2 passes on the SIMD32 dot hardware (`Write8PassWMMA = 32` cycles). At one wave/SIMD, the wave's branch redirect and `s_delay_alu` boundaries can leave the FIFO partly empty (`268.8 / 8 = 33.60` cycles/WMMA). At two, four, and eight waves/SIMD, co-resident waves keep the four-entry FIFO populated across one wave's redirect, so the interval falls to `33.33`, `32.96`, and `32.81` cycles/WMMA, approaching the 32-cycle dot-pipe service time without a wave-count-dependent hardware mode switch.

## ATT evidence

Thread trace was captured on gfx1151 through `rocprofv3 --att`. Because the target ID on gfx10+ selects a WGP, a one-workgroup launch can miss it. Captures used `--grid-x 20` with `--att-target-cu 0 --att-simd-select 0` (or `--att-target-cu -1` to auto-select an active non-harvested WGP) to capture steady-state wave32 instruction timelines reliably. Warm-dispatch selection (`--kernel-iteration-range` or a warm dispatch index) avoided the cold first dispatch.

On gfx10+, `time + stall` is issue time, `duration - stall` is execution occupancy, `idle` is pre-issue sequencer wait, and `stall` is post-selection execution-unit admission backpressure:
- Every `v_wmma_f32_16x16x16_f16` has `duration - stall = 1` cycle. The ~32-33 cycles per WMMA is pipeline latency and FIFO drain interval, not occupancy of the SIMD issue slot.
- In `base-128`, WMMAs 2-4 issue in consecutive single cycles, WMMA 5 stalls `24.90` cycles, and WMMAs 6-8 each stall `32.87` cycles. In `novopd-128`, five C-reuse WMMAs enter an empty pipe back-to-back in five single cycles (one executing plus four buffered).
- Adjacent WMMAs writing and reading the exact same accumulator forward C internally at one-cycle issue spacing, even across an intervening `s_delay_alu`. Any intervening VALU instruction breaks C-reuse and forces the next WMMA on that accumulator to wait about 33 cycles.
- `s_delay_alu` executes in zero cycles, produces no ATT hit record, and decodes `instskip` with `SAME = 0`, `NEXT = 1`, and `SKIP_1 = 2`. Its dependency resolves against the producer class's actual completion: ~5 cycles for ordinary VALU, matrix-pipe completion for WMMA.
- Ready single-wave instructions (`s_mov_b32`, `s_add_i32`, `v_mov_b32`, `v_add_f32`, `v_dual_mov_b32`, `v_dual_add_f32`, and C-reuse `v_wmma`) issue back-to-back at one-cycle spacing.
- ATT timelines are identical for `wg-x = 32`, `64`, and `128` (one wave on one, two, or four SIMDs of a WGP), confirming zero cross-SIMD or cross-WGP WMMA contention.
- All four base-variant loops are `80-116` bytes. A taken backward branch jumps to an address already in the wave's two-line instruction window, so it does not touch the L0I tag arrays, but it still charges an approximately 5.4-cycle redirect bubble to `SQ_WAIT_IFETCH`.

### Two-stage wave scheduling

- Stage 1 - pre-issue sequencer and per-SIMD arbiter (`ATT Idle`, `SQ_WAIT_ANY`). Each wave checks IB non-empty, post-branch redirect, `s_waitcnt`, `s_waitcnt_depctr`, `s_barrier`, scalar/EXEC readiness, and active `s_delay_alu` timers. The RDNA 3.5 arbiter selects one ready wave per cycle per SIMD by `{min(3, SysPrio + UserPrio), WaveAge}` without checking general VGPR scoreboard readiness. A wave held by `s_delay_alu` stays in Stage 1 so co-resident waves can issue.
- Stage 2 - per-SIMD post-issue FIFO and pipeline credits (`ATT Stall`, `SQ_WAIT_INST_ANY` / `SQ_WAIT_INST_VALU`). Once selected, a WMMA, VOPD, or VALU instruction claims one of eight per-SIMD post-issue/pipeline credits (`valuPostIssueDepth = 8`: one instruction executing plus seven buffered behind an active WMMA). WMMAs additionally respect the four-entry matrix-pipe limit (`wmmaPipeDepth = 4`).
- Each admitted instruction returns its credit seven cycles after its shared-pipe service window (`valuCreditTailCycles = 7`). A full FIFO/credit window, an unguarded RAW, or an operand-port conflict stalls the selected wave at Stage-2 admission.
- `novopd-128` and the single-wave `K >= 8` ratio traces exposed this shared admission path. In `novopd-128`, four independent `v_add_f32` each stall `32.87` cycles (`187.38` ATT stall cycles versus `187.85` `SQ_WAIT_INST_VALU` cycles/iteration). In `k8-vop2` and `k16-vopd`, seven VALU/VOPD instructions queue behind an active WMMA at one-cycle spacing before the eighth stalls `33.00` cycles waiting for that WMMA's credit.

### WMMA accumulator rules

- Same-accumulator C-reuse. `WMMA(D, A, B, D)` followed by `WMMA(D, A', B', D)` forwards C inside the matrix pipe. Both issue at one-cycle spacing into the four-entry FIFO. Zero-cycle specials (`s_delay_alu`, `s_nop`, `s_clause`, `s_setprio`, `buffer_gl0_inv`) preserve the edge. A real VALU/SALU instruction breaks it.
- Disjoint accumulators. `WMMA(acc0)` then `WMMA(acc1)` has no RAW hazard. Independent accumulators stream without a 33-cycle wait. Only FIFO capacity and execution-pipe/operand-port contention apply.
- D-to-A/B. A WMMA result read as matrix A or B of a later WMMA has no internal forwarding. Full matrix writeback (about 33-35 cycles) is required, as in FlashAttention's $P = QK^T$ feeding $O = PV$.

### RDNA 3.5 organization and model sources

Each WGP contains 2 CUs and 4 independent SIMD32 engines, with 16 resident wave32 slots per SIMD32. Each SIMD32 owns private wave instruction buffers, a one-instruction-per-cycle issue arbiter, a 1,536-VGPR/lane vector register file organized into 4 banks (`vgpr % 4`), dual 32-lane vector execution pipes (`Float/Int` + `Float`, enabling wave32 VOPD), a 32-pass dot2 matrix unit, and a quarter-rate 8-lane transcendental unit. Scalar ALU/SMEM and branch units sit above the SIMD32s at the CU/WGP front end.

The mechanism sources are the RDNA 3.5 ISA (§1.2, §2.1, §5.7, §7.6, §7.9.1, §16), AMD LLVM (`SISchedule.td`, `GCNHazardRecognizer.cpp`, `AMDGPUInsertDelayAlu.cpp`), AMD dual-VALU/scheduler patents (US20240168719A1 / US12299413B2, EP3803583B1), and the ATT/PMC traces above.

## Study results

### Study 1: Independent accumulators, C-reuse, and D-to-A/B

The probe cycles eight WMMAs per repeat group across two or four accumulator ranges:

| Kernel | Schedule |
|---|---|
| `wmma_dualwave_scheduler_kernel` | 8 dependent WMMAs into one accumulator (`base`) |
| `wmma_indep2_scheduler_kernel` | 8 WMMAs round-robin over 2 accumulators |
| `wmma_indep4_scheduler_kernel` | 8 WMMAs round-robin over 4 accumulators |
| `wmma_indep2_valu_scheduler_kernel` | 2 accumulators, 8 adds compiler-paired into 4 `v_dual_add_f32` per group |
| `wmma_indep4_valu_scheduler_kernel` | 4 accumulators, 8 adds compiler-paired into 4 `v_dual_add_f32` per group |
| `wmma_dab_chain_scheduler_kernel` | WMMA writes `v[9:16]`, next WMMA reads `v[9:16]` as A alongside distinct B (`v[25:32]`), accumulating `16 * repeat_groups` into `v[1:8]` |

Hardware slopes are $\Delta\text{SQ\_BUSY\_CYCLES}/\Delta R$ with $\Delta R=768$ repeat groups, divided by the WMMAs per SIMD in that interval:

| Variant | `wg-x` | Waves/SIMD | HW cycles/WMMA | Model | Error |
|---|---:|---:|---:|---:|---:|
| `indep2` | 128 | 1 | 32.99 | 33.33 | +1.06% |
| `indep2` | 512 | 4 | 33.00 | 33.33 | +1.02% |
| `indep4` | 128 | 1 | 33.01 | 33.33 | +0.99% |
| `indep4` | 512 | 4 | 32.99 | 33.33 | +1.04% |
| `indep2-valu` | 128 | 1 | 33.72 | 33.83 | +0.33% |
| `indep2-valu` | 512 | 4 | 33.80 | 33.83 | +0.10% |
| `indep4-valu` | 128 | 1 | 33.86 | 33.83 | -0.08% |
| `indep4-valu` | 512 | 4 | 33.85 | 33.83 | -0.05% |
| `dab` | 128 | 1 | 34.98 | 35.00 | +0.05% |
| `dab` | 512 | 4 | 34.92 | 34.83 | -0.26% |

Deterministic deltas are exact for `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES` on every variant, and `wmma_dab_chain_scheduler_kernel` verifies its computed `16 * repeat_groups` output on every lane in both hardware and simulation. The D-to-A/B kernel's `v_nop` schedules as a one-cycle VALU instruction and is counted exactly.

Findings:
- Disjoint accumulator ranges do not wait for a 33-cycle RAW. The scoreboard must track each destination VGPR range, never a per-wave "WMMA busy" flag.
- C-reuse is strictly the adjacent same-destination edge through Src2/C. A different destination or any intervening VALU/SALU breaks it.
- D-to-A/B waits for full matrix writeback (35 cycles at one wave), and reading three distinct 8-VGPR operands (`Src0 != Src1` plus non-C-reuse `Src2`) adds one VGPR-bank read cycle per WMMA in the shared SIMD pipe (`34.92` cycles/WMMA at four waves vs `34.83` in the model).
- The independent-accumulator versions run at the same pipe interval as the dependent base kernel. Accumulator independence changes which stall applies, not the matrix-pipe throughput.

### Study 2: VALU and VOPD co-issue ratio

#### Single-accumulator baseline

Before the independent probes, `wmma_valu_scheduler_kernel` (`--valu`, 4 `v_dual_add_f32` per group), `wmma_valu_chain_scheduler_kernel` (`--valu-chain`, 8 `v_add_f32` interleaved 1-for-1 between WMMAs), and `wmma_valu_novopd_scheduler_kernel` (`--valu-novopd`, 8 unpaired `v_add_f32` in bursts of 2, 4, and 2) all kept one accumulator tuple `v[0:7]`. Inserting VALU simultaneously broke C-reuse and triggered the 33-cycle accumulator RAW, so these numbers measure both effects together:

| Case | Baseline ms | Interleaved ms | Increase | Marginal cycles/group | Marginal cycles/VALU inst |
|---|---:|---:|---:|---:|---:|
| 1 wave/SIMD, independent VOPD (`wg-x=128`, 4 VOPD) | 11.7865 | 11.9748 | +1.60% | +5.4 | 1.35 |
| 1 wave/SIMD, dependent chain (`wg-x=128`, 8 VOP2) | 11.7865 | 12.1453 | +3.05% | +8.4 | 1.05 |
| 1 wave/SIMD, independent VOP2 (`wg-x=128`, 8 VOP2) | 11.7865 | 12.1530 | +3.11% | +8.4 | 1.05 |
| 4 waves/SIMD, independent VOPD (`wg-x=512`, 4 VOPD) | 46.1588 | 47.1740 | +2.20% | +23.2 | 5.80 (1.45/wave) |
| 4 waves/SIMD, dependent chain (`wg-x=512`, 8 VOP2) | 46.1588 | 48.0953 | +4.20% | +44.3 | 5.54 (1.38/wave) |
| 4 waves/SIMD, independent VOP2 (`wg-x=512`, 8 VOP2) | 46.1588 | 48.1752 | +4.37% | +46.2 | 5.77 (1.44/wave) |

These cases motivated the two-independent-accumulator ratio probe, where a C-reuse break is impossible and the remaining slope is VALU/pipe contention.

#### Independent-accumulator ratio

Topology A serializes WMMA and ordinary VALU/VOPD on one shared execution pipe downstream of the issue/FIFO stage. Topology B keeps a parallel 32-pass dot sub-pipe and a 1-cycle VALU/VOPD sub-pipe behind the same issue port and four-entry input FIFO, which would produce a low-slope shadow plateau until the VALU issue stream itself saturates. Topology B was originally motivated by attention-shaped staging, where 32 adds or 16 VOPDs beside one WMMA appeared to cost only `+6.7` cycles rather than a serialized `+16` to `+32`. The register-only sustained sweep does not reproduce that as a general parallel-VALU WMMA sub-pipe, so the staging case remains an attention-probe question.

The ratio kernels keep two independent accumulators and place `K` independent FP32 adds after each WMMA, with `K = 0, 1, 2, 4, 8, 16, 24, 32`. VOP2 mode emits one `v_add_f32_e32` per add. VOPD mode emits `K/2` `v_dual_add_f32` instructions. `__builtin_amdgcn_sched_barrier(0)` locks the order so the measured VALU instructions really sit between WMMAs. The kernel writes the sum of both accumulators, so verification covers every WMMA.

Two WMMAs per loop iteration keep the body compact. At `K=24` and `K=32` the loop spans three 128 B lines (up to 292 B), and the unified front end (`4 x 64 B` per-wave IB plus the shared per-SIMD `4 KiB` / `32 x 128 B` FIFO front buffer) retains the loop without touching L0I, keeping `ΔSQC_ICACHE_HITS = 0` and fetch wait at 5.0 cycles/wave/iteration across the entire `K = 0..32` sweep. The built HSACO is disassembled to confirm WMMA/add order, VOPD pairing, and the absence of compiler-hoisted WMMAs. Source order is never assumed without those barriers.

At four waves/SIMD (`wg-x=512`), cycles per WMMA are:

| K adds/WMMA | VOP2 HW | VOP2 model | VOPD HW | VOPD model |
|---:|---:|---:|---:|---:|
| 0 | 33.05 | 33.33 | - | - |
| 1 | 34.78 | 34.33 | - | - |
| 2 | 35.82 | 35.33 | 34.67 | 34.33 |
| 4 | 38.08 | 37.33 | 35.83 | 35.33 |
| 8 | 42.31 | 42.88 | 37.96 | 37.33 |
| 16 | 50.31 | 49.46 | 42.19 | 42.94 |
| 24 | 58.33 | 57.46 | 46.18 | 45.46 |
| 32 | 66.21 | 65.46 | 50.28 | 49.46 |

The largest `SQ_BUSY_CYCLES` error at four waves/SIMD is 1.96% (`SQ_WAVE_CYCLES` is within 3.17%). The marginal cost converges to one shared SIMD cycle per instruction: VOP2 costs about `1.04` cycles per add at `K=32`, and VOPD costs about `1.08` cycles per VOPD instruction (`0.54` per add). The absence of a wide low-slope shadow plateau supports Topology A and does not support Topology B at sustained occupancy.

At one wave/SIMD (`wg-x=128`), cycles per WMMA are:

| K adds/WMMA | VOP2 HW | VOP2 model | VOPD HW | VOPD model |
|---:|---:|---:|---:|---:|
| 0 | 33.19 | 33.33 | - | - |
| 1 | 35.04 | 34.33 | - | - |
| 2 | 35.89 | 35.83 | 35.03 | 35.33 |
| 4 | 37.74 | 37.83 | 36.05 | 36.33 |
| 8 | 53.51 | 52.83 | 37.80 | 38.33 |
| 16 | 61.54 | 60.83 | 52.89 | 52.83 |
| 24 | 69.63 | 68.83 | 57.53 | 56.83 |
| 32 | 77.63 | 76.83 | 61.49 | 60.83 |

All 14 single-wave ratio cells are within 2.02% of hardware (`SQ_WAIT_INST_VALU = 64.7` vs `66.0` cycles/iteration at `N_valu >= 8`). When `N_valu <= 7` instructions follow each WMMA (`K <= 4` in VOP2, `K <= 8` in VOPD), all VALUs after the second WMMA fit into the eight-entry per-SIMD post-issue credit window (`1` executing WMMA + `7` queued VALUs), so the ~18-cycle scalar/SCC/redirect loop tail (`s_add_i32`, `s_cmp_eq_u32`, 8-cycle SCC wait, `s_cbranch_scc0`, and 5-cycle redirect) overlaps the second WMMA's 33-cycle drain.

When `N_valu >= 8` (`K >= 8` in VOP2, `K >= 16` in VOPD), the eighth VALU instruction blocks at Stage-2 admission (`stall = 33.00` cycles in ATT on both bank-clean VOPD and VOP2-only kernels) until the second WMMA returns its credit, exposing the scalar/redirect tail after the matrix pipe drains (`~45.5 + N_valu` cycles/WMMA). At four waves/SIMD, co-resident waves hide each wave's scalar/redirect tail and recover the linear `33.33 + N_valu` slope without any wave-count mode switch.

### Study 3: Full-occupancy 16-cell baseline

The four base variants (`base`, `valu`, `chain`, `novopd`) were measured at `wg-x = 128, 256, 512, 1024` and `repeat-groups = 256, 1024`. The gate uses $\Delta M = M(1024)-M(256)$ over $\Delta R=768$, which cancels prologue and epilogue noise. Busy-cycle slope errors are:

| Variant | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|
| `base` | -1.19% | -0.69% | +0.27% | +0.70% |
| `valu` | -1.70% | -1.02% | -0.61% | -0.44% |
| `chain` | +0.50% | -1.83% | -1.18% | -0.93% |
| `novopd` | -1.09% | -1.30% | -1.11% | -1.04% |

Deterministic deltas are exact on all 16 cells for `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES`. `SQ_WAVE_CYCLES` slopes are within 1.83% after normalizing by waves per SIMD.

Wait attribution:
- Wait attribution: across all 54 cells (Suite 1, Study 1, and Study 2), the combined Stage-1 + Stage-2 ALU/admission wait (`delay_alu_wait + issue_wait + scoreboard_wait` vs `SQ_WAIT_DELAY_ALU + SQ_WAIT_INST_ANY`) passes `compare_pmc.py` (within 10% of `SQ_WAVE_CYCLES`).
- Stage-1 `SQ_WAIT_DELAY_ALU` (`ATT Idle`) and Stage-2 `SQ_WAIT_INST_ANY` (`ATT Stall`) are disjoint consecutive stages ahead of the same 33-cycle SIMD pipe: on multi-WMMA queues, hardware hands residual FIFO wait from Stage 1 to Stage 2 after roughly one WMMA interval (`novopd-128`, `valu-512`), whereas the model resolves `s_delay_alu` against full pipe completion, conserving total wait while shifting part of multi-WMMA queue tails between the two buckets.
- Instruction fetch wait is 5.0 cycles per wave per iteration in the model across all 54 cells against 4.9-5.4 on hardware, with `SCCToBranchCycles = 9` (`ATT Idle = 7.99` on `s_cbranch_scc0` after `s_cmp_eq_u32`) and the unified `4 x 64 B` per-wave IB + `4 KiB` shared per-SIMD FIFO front buffer.

`SQ_BUSY_CYCLES` is a per-SIMD busy counter: the model's `cu_busy_cycles` is the busiest SIMD's timeline, so one workgroup per CU aligns without summing across SIMDs. `SQ_WAVE_CYCLES` has a different wave-lifetime boundary, which the slope gate avoids.

### Counter determinism and prologue cancellation

Deterministic instruction and wave counters are exact across repeated fixed-clock collections on the base kernels: `SQ_INSTS_ALL`, VALU, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, SALU, branch, and `SQ_WAVES`. `SQC_ICACHE_HITS` is only `12-23` total per kernel with `SQC_ICACHE_MISSES = 1`. Steady-state loop iterations do not touch the L0I tag arrays despite the approximately 5.4-cycle fetch/redirect bubble.

A single-dispatch `repeat-groups=1024` PMC still includes prologue `s_load` latency (`SQ_WAIT_CNT_LGKM` is `3,989-6,548` wave-cycles on hardware at `wg-x=128`) and epilogue `global_store_b32` drain. Those make `SQ_BUSY_CYCLES`/group 5-22 cycles above the `repeat-groups=65536` steady-state value. The `M(1024)-M(256)` slope cancels both. On RDNA 3.5, `SQ_WAVE_CYCLES = ActiveInstCycles + SQ_WAIT_ANY + SQ_WAIT_INST_ANY`: `SQ_WAIT_ANY` aggregates pre-issue holds (`ATT Idle`) and `SQ_WAIT_INST_ANY` aggregates post-selection admission stalls (`ATT Stall`, including `SQ_WAIT_INST_VALU` and scalar `SQ_WAIT_INST_SCA`).

In `novopd-128`, `SQ_WAIT_ANY = 305,256` and `SQ_WAIT_INST_ANY = 769,480`, which with `82,084` active cycles sum to `SQ_WAVE_CYCLES = 1,156,820`. Dividing `SQ_WAIT_INST_VALU` by `waves * repeat_groups` matches summed per-instruction ATT `stall` to `<0.5` cycles/iteration: `base-128` `123.88` versus `123.51`, `valu-128` `17.00` versus `17.01`, `chain-128` `0.00` versus `0.00`, and `novopd-128` `187.85` versus `187.38`. Because Stage-1 `SQ_WAIT_DELAY_ALU` and Stage-2 `SQ_WAIT_INST_ANY` drain the same downstream SIMD pipe sequentially, their sum is invariant across queue-handoff depth and is gated tightly across all 54 cells.

## Timing model

The validated WMMA path uses one unified integer-cycle mechanism set shared across all gfx1151 probes (with no kernel-class switches):
- Issue and arbitration. RDNA3.5 decoders pass through in the issue cycle. Every VALU/VOPD occupies one SIMD issue slot. Each SIMD uses the RDNA 3.5 `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` arbiter with a 4-cycle age quantum and a uniform-reset per-SIMD 32-bit LFSR tie-breaker (closed in `issue-scale-probe.md`). `s_delay_alu` is zero-cycle, preserves `LastScalarIssueCycle` (only `ExeUnitScalar` updates SALU history), and resolves its dependency code against the target instruction's current VALU/scalar history.
- WMMA pipe and post-issue credit FIFO. Each SIMD has a four-entry WMMA limit (`wmmaPipeDepth = 4`) inside an eight-entry shared VALU/VOPD/WMMA credit window (`valuPostIssueDepth = 8`, returning credits `valuCreditTailCycles = 7` cycles after pipe service). WMMA admission uses a 33-cycle interval plus one extra cycle every third WMMA (33.33 average), plus one extra VGPR-bank read cycle (`wmmaDistinctOperandCycles = 1`) when a non-C-reuse WMMA reads distinct A and B ranges (`Src0 != Src1`). A non-C-reuse consumer waits at least 35 cycles from issue for writeback.
- VALU charge and post-FIFO retirement. Each non-WMMA VALU/VOPD instruction consumes one post-issue credit and advances `WMMAPipeReady` by one cycle (without double-gating behind the 5-entry ordinary-VALU FIFO when queued behind an active WMMA). In-order VALU scoreboarding uses five-cycle forwarding (8 cycles / 4-pass pipe occupancy for quarter-rate 32-bit integer multiplies and transcendentals), while `s_delay_alu` observes post-FIFO retirement (`pipeEnd + 2` when queued behind an active WMMA, `now + 5` on an idle pipe).
- C-reuse. The tied C operand of an adjacent same-destination WMMA bypasses the register scoreboard. Zero-cycle specials preserve the edge. A real VALU/SALU breaks it.
- Scoreboard and branch latency. Per-VGPR-range busy counters, five cycles for ordinary VALU, a 4-entry per-SIMD SALU FIFO, 35 cycles for non-C-reuse WMMA, and `SCCToBranchCycles = 9` between a scalar SCC producer and `s_cbranch_scc0/1`. D-to-A/B is an ordinary source hazard on the WMMA result range.
- Fetch. 64 B demand-fetch blocks inside a `4 x 64 B` (`256 B`) per-wave IB backed by a shared per-SIMD `4 KiB` (`32 x 128 B`) FIFO front buffer and the 32 KiB 4-way modulo-indexed L0I (`L1I` bank latency `6`), charging a five-cycle redirect bubble (`rdna35BranchRedirectCycles = 6`) for taken backward branches. Demand fetch records a fetch request. The no-progress cutoff keeps ticking while a fetch, memory return, branch bubble, or WMMA/SALU FIFO slot is outstanding.
- Special instructions. `v_nop` decodes as a one-cycle VALU no-op. `s_waitcnt`, `s_waitcnt_depctr`, `s_clause`, `s_setprio`, `s_sleep`, `s_wakeup`, `s_barrier`, and `s_endpgm` execute in the scheduler.

## Validation results and gate criteria

The gate targets steady-state slopes and marginal derivatives, not prologue/epilogue parity. Upstream `gfx942` calibration gates microbenchmarks at `<= 5%` steady-state slope error with CPI-stack sanity checks (`docs/mi300x-v1.1-benchmark-parity.md`). This probe gates all 54 cells (16 base, 10 Study 1, and 28 Study 2 ratio cells) at `<= 2.5%` / `<= 3.5%` on `dSQ_BUSY_CYCLES/dR` (`<= 2.0%` MAPE) and `<= 3.5%` (1-wave/SIMD) / `<= 5.0%` (multi-wave) on `dSQ_WAVE_CYCLES/dR` (`<= 2.5%` MAPE).

Validation used `go test` on the CU/sample/timing-configuration packages, `golangci-lint`, and the centralized timing gate. Hardware baselines are tracked in `amd/tests/deterministic/gfx1151/timing_gates/references/wmma_pmc.json`. Current-model outputs are generated by `run_timing_gates.sh`.

`compare_pmc.py` gates all 54 cells on:
- exact deterministic instruction and wave-count deltas, and zero steady-state L0I loop traffic (`dICache`),
- `dSQ_BUSY_CYCLES/dR` (primary WGP throughput metric) within 2.5% on Suite 1 + Study 1 (26 cells), within 3.5% on Study 2 (28 cells), and `<= 2.0%` 54-cell MAPE,
- `dSQ_WAVE_CYCLES/dR` within 3.5% on single-wave-per-SIMD (`wg=128`) cells, within 5.0% on multi-wave (`wg=256, 512, 1024`) cells, and `<= 2.5%` 54-cell MAPE,
- combined Stage-1 + Stage-2 wait share (`SQ_WAIT_DELAY_ALU + SQ_WAIT_INST_ANY`) within 5.0% of hardware (10% of `SQ_WAVE_CYCLES`),
- fetch wait within 1.5 cycles per wave per iteration across all 54 cells (including three-line `K=24, 32` loops).

Cross-probe non-regression rule: on hardware, multi-wave cells exhibit a ~2-2.5% gap between `SQ_BUSY_CYCLES` and `SQ_WAVE_CYCLES` (`337.5` vs `329.6` on `ratio-k16-vopd-512`) from natural wave-exit drain skew across 4 waves/SIMD, whereas deterministic simulation keeps co-resident waves phase-locked to a periodic orbit sensitive to prologue timing. When later microkernels replace front-end or scalar placeholders with true RDNA 3.5 mechanisms (such as keeping `InstBuffer` across not-taken branches or partitioning `ScalarUnit`/`BranchUnit` per CU), a ~1-1.5% multi-wave `SQ_WAVE_CYCLES` phase-orbit shift (`3.1% -> 4.2%-4.9%`) while `SQ_BUSY_CYCLES` stays within `<= 3.5%` is expected.

The calibrated model does not fit unphysical constants (such as lowering `SCCToBranchCycles` or shrinking `InstBufByteSize` below 512 B) to force multi-wave `SQ_WAVE_CYCLES` under an artificial 3.5% cliff.

Current result: all 54 gated cells pass the documented thresholds under the unified `-gpu gfx1151` model (`compare_pmc.py` exits `0`, `dICache = 0` and fetch wait `5.0` on all 54 cells). Following `wmma-hazard-and-vgpr-probe.md` (which replaced the interim `wmmaPipeDepth = 4`, `33.33` average cadence, and completion-based `s_delay_alu` approximations with the shared 8-entry FIFO, `33/34`-cycle cadence, 1-cycle `VALU -> WMMA` switch, and two-stage `s_delay_alu` release):
- `dSQ_BUSY_CYCLES/dR`: 54-cell busy MAPE improved from `1.23%` to `0.68%` (Suite 1 `base/valu/chain/novopd` all within `0.22%`, worst Study 1 error `+1.48%` on `dab-128`, worst Study 2 error `-2.83%` on `ratio-k8-vop2-128`).
- `dSQ_WAVE_CYCLES/dR`: 54-cell wave MAPE improved from `0.93%` to `0.67%` (worst single-wave error `-2.83%` on `ratio-k8-vop2-128`, worst multi-wave error `-1.91%` on `ratio-k32-vopd-512`), and the Stage-1/Stage-2 wait split now matches hardware across `base-128..1024` and `novopd-128..1024`.

Each hardware point used a fixed 1500 MHz clock. Warmup counts were `400` at `wg-x=128`, `200` at `wg-x=256`, and `100` at `wg-x=512, 1024`. Reported SCLK was verified at 1494-1500 MHz. PMC profiling isolated the single timed dispatch (excluding warmup and verification dispatches) and split counters into three groups (instruction/wave counts, busy/wave/wait-inst cycles, pre-issue waits and L0I cache) to avoid `Error 38`. Cold-cache passes used application replay. Kernel replay was reserved for warmed L0I/SQC measurements.

## Implementation status

Implemented and covered by tests:
- `s_delay_alu` resolves each dependency against the wave's VALU/scalar history at target time, decodes `offset = min(instskip, 5)`, and preserves `LastScalarIssueCycle` and WMMA C-reuse across zero-cycle specials.
- RDNA3.5 decoders pass through in the issue cycle. Every VALU/VOPD takes one issue cycle. The MI300X `isFastVALU` two-cycle penalty is off this path.
- The vector decoder queue is limited to one queued instruction per SIMD, with per-SIMD `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` 4-cycle-quantum arbitration + uniform-reset 32-bit LFSR tie-breaking (`IssueRotation = false`, zero kernel-class switches). This preserves the fix for the earlier +54%/+114% cross-SIMD prologue-VOPD starvation bug while matching `issue-scale-probe.md` multi-wave fairness.
- Per-SIMD four-entry WMMA pipe (`wmmaPipeDepth = 4`) inside an eight-entry shared VALU/VOPD/WMMA credit window (`valuPostIssueDepth = 8`, `valuCreditTailCycles = 7`), 33.33-cycle phase, +1 VGPR-bank read cycle for distinct A/B operands without C-reuse, and 35-cycle non-C-reuse writeback latency. The single-wave/multi-wave latency switch, `WMMAWaves`, `HasWMMA`, and `WMMAPipeDebt` are removed.
- Causal one-cycle VALU pipe charge and post-FIFO `s_delay_alu` retirement timing. `insttracer.go` reports `cu_VOPD_inst_count`, matching `SQ_INSTS_DUAL_VALU_WAVE32`. SMEM is counted separately from SALU, so `SQ_INSTS_SALU` is exact. gfx1151 uses 128 B instruction lines (`Log2CachelineSize = 7`) and 64 B fetch blocks (`InstFetchByteSize = 64`).
- Per-destination scoreboard ranges, C-reuse gating, 4-entry per-SIMD SALU FIFO, and `SCCToBranchCycles = 9`. `wmma_dab_chain_scheduler_kernel` computes and verifies `16 * repeat_groups` and matches hardware within 0.26%.
- Unified front end (`4 x 64 B` per-wave IB with `S_SET_INST_PREFETCH_DISTANCE` retention + shared per-SIMD `4 KiB` FIFO front buffer) and five-cycle redirect (`rdna35BranchRedirectCycles = 6`) for taken backward branches. Fetch wait is 5.0 versus 4.9-5.4 cycles and `dICache = 0` across all 54 cells.
- Demand line fetch records `RecordFetchRequest()`. The scheduler no longer stops the clock while asynchronous fetch, memory, branch, SALU FIFO, or WMMA work is outstanding.
- The `waveInDelayALURegion` heuristic is removed. Wait attribution checks Stage-1 `s_delay_alu` before Stage-2 SIMD pipe/credit backpressure (`issue_wait_wmma`, `issue_wait_valu`, `issue_wait_vopd`), passing `compare_pmc.py` across all 54 cells.
- `v_nop` is decoded and executed as a one-cycle VALU no-op.
- `compare_pmc.py` gates all 54 cells (16 base, 10 Study 1, 28 Study 2), deterministic counts, L0I loop retention, cycle slopes, wait-sum share, and fetch wait.

Known boundaries:
- The earlier Stage-1 `s_delay_alu` vs Stage-2 `SQ_WAIT_INST_ANY` handoff gap on `base` and `novopd` and the interim `wmmaPipeDepth = 4` / `33.33` cadence approximations are resolved in `wmma-hazard-and-vgpr-probe.md` (which also documents the current shared 8-entry FIFO, `33/34`-cycle cadence, 1-cycle `VALU -> WMMA` switch, and two-stage `s_delay_alu` implementation).
- `s_clause`/`s_setprio`/`s_sleep`/`s_wakeup`, `s_waitcnt_depctr` forwarding (`va_sdst`/`va_vcc`/`sa_sdst`), and steady-state L0I/front-buffer capacity are calibrated and closed in `issue-scale-probe.md`. GL1/GL2 next-line instruction prefetch belongs in `cache-hierarchy-bw-probe.md`. LDS/barriers are closed in `lds-fragment-probe.md`. VOPD same-bank VGPR conflicts (`valu_bank`) and prologue/launch dispatch overhead belong in their respective probes.

## Correctness and verification results

- Hardware and simulator launches verify every output lane for all WMMA scheduler variants: base, `valu`, `valu-chain`, `valu-novopd`, `indep2`, `indep4`, `indep2-valu`, `indep4-valu`, the `K=0..32` VOP2/VOPD ratio kernels, and `wmma_dab_chain` (which verifies `16 * repeat_groups`).
- Both functional emulation and timing launches pass the built-in verification. Hardware and simulator outputs match bit-for-bit for the exercised study matrix.
- Fixed-clock hardware measurements are stored with the WMMA artifacts listed above. Simulator sweeps use the unified `-gpu gfx1151` configuration with matching kernel symbols.

## Reproduction commands

Build and run the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 2 --wg-x 256 --grid-x 2 --warmup 1 --iters 1
```

Run functional and timing simulator checks:

```bash
go run ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 -repeat-groups 2 -wg-x 256 -grid-x 2

go run ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler \
  -timing -gpu gfx1151 -disable-rtm -arch rdna35 \
  -repeat-groups 256 -wg-x 256 -grid-x 1
```

Run the validation gate:

```bash
go test ./amd/timing/cu/... ./amd/samples/sample/... ./amd/samples/runner/timingconfig/...
golangci-lint run ./... --timeout=10m
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes wmma
```

Select study variants on hardware with `--indep2`, `--indep4`, `--indep2-valu`, `--indep4-valu`, `--valu-ratio K --ratio-vop2`, `--valu-ratio K --ratio-vopd`, or `--dab`. In the simulator pass the matching kernel symbol such as `-kernel wmma_ratio_vop2_k8_scheduler_kernel` or `-kernel wmma_dab_chain_scheduler_kernel`.
