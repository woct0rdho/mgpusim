# gfx1151 WMMA Dual-Wave Scheduler Timing Model

## Purpose

This microkernel isolates wave32 WMMA execution without VMEM or LDS traffic. It calibrates:
- `v_wmma_f32_16x16x16_f16` functional semantics and result latency
- WMMA issue, FIFO buffering, C-reuse, and D-to-A/B writeback
- SIMD and WGP scheduler competition at one to eight waves per SIMD
- VALU/VOPD co-issue with independent WMMA accumulators
- front-end pressure from a repeated WMMA instruction stream

The base kernel executes eight dependent WMMA instructions per repeat group and writes one accumulator value per lane. The independent-accumulator, VALU-ratio, and D-to-A/B probes live in the same HSACO and are selected by `benchmark.cpp` flags.

### Functional and reporting status

The hardware and simulator harnesses verify every output lane. The WMMA probe calls `EnableVerification()` itself. The sample `-verify` flag only updates the wrapper experiment. Emulation and timing launches both pass the output check. `-report-wavefront-state`, `-report-frontend-state`, and `-report-all` collect `WavefrontState`, `FrontendState`, `SchedulerPopulation`, and CPI metrics. The reporter injects CU trackers from an after-initialization hook, so it no longer asks for a CU middleware before the CU exists.

## Hardware Baseline at a Fixed Clock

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

## ATT Evidence

Thread trace is available on gfx1151 through `rocprofv3 --att`. Because the target ID on gfx10+ selects a WGP, a one-workgroup launch can miss it. Launching `--grid-x 20` with `--att-target-cu 0 --att-simd-select 0` reliably captures steady-state wave32 instruction timelines. Use a warm dispatch (`--kernel-iteration-range` or a warm dispatch index). ATT otherwise traces the cold first dispatch.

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
- Stage 2 - per-SIMD post-issue and operand FIFO (`ATT Stall`, `SQ_WAIT_INST_VALU`). Once selected, a VALU/VOPD/WMMA instruction enters a four-entry per-SIMD FIFO ahead of VGPR bank read and execution. A full FIFO, an unguarded RAW, or an operand-port conflict stalls the selected wave at SIMD admission. `novopd-128` proves that VALU shares this admission path: after WMMAs fill `{1 executing + 4 FIFO}`, WMMA 1 enters at `idle = 35.88`, WMMA 2 stalls `22.91` cycles for the next slot and then blocks on its non-C-reuse `v[0:7]` dependency, and four independent `v_add_f32` each stall `32.87` cycles (`22.91 + 4*32.87 + 32.99 = 187.38` ATT stall cycles versus `187.85` `SQ_WAIT_INST_VALU` cycles/iteration).

### WMMA accumulator rules

- Same-accumulator C-reuse. `WMMA(D, A, B, D)` followed by `WMMA(D, A', B', D)` forwards C inside the matrix pipe. Both issue at one-cycle spacing into the four-entry FIFO. Zero-cycle specials (`s_delay_alu`, `s_nop`, `s_clause`, `s_setprio`, `buffer_gl0_inv`) preserve the edge. A real VALU/SALU instruction breaks it.
- Disjoint accumulators. `WMMA(acc0)` then `WMMA(acc1)` has no RAW hazard. Independent accumulators stream without a 33-cycle wait. Only FIFO capacity and execution-pipe/operand-port contention apply.
- D-to-A/B. A WMMA result read as matrix A or B of a later WMMA has no internal forwarding. Full matrix writeback (about 33-35 cycles) is required, as in FlashAttention's $P = QK^T$ feeding $O = PV$.

### RDNA 3.5 organization and model sources

Each WGP contains 2 CUs and 4 independent SIMD32 engines, with 16 resident wave32 slots per SIMD32. Each SIMD32 owns private wave instruction buffers, a one-instruction-per-cycle issue arbiter, a 1,536-VGPR/lane vector register file organized into 4 banks (`vgpr % 4`), dual 32-lane vector execution pipes (`Float/Int` + `Float`, enabling wave32 VOPD), a 32-pass dot2 matrix unit, and a quarter-rate 8-lane transcendental unit. Scalar ALU/SMEM and branch units sit above the SIMD32s at the CU/WGP front end.

The mechanism sources are the RDNA 3.5 ISA (§1.2, §2.1, §5.7, §7.6, §7.9.1, §16), AMD LLVM (`SISchedule.td`, `GCNHazardRecognizer.cpp`, `AMDGPUInsertDelayAlu.cpp`), AMD dual-VALU/scheduler patents (US20240168719A1 / US12299413B2, EP3803583B1), and the ATT/PMC traces above.

## Study Results

### Study 1: Independent accumulators, C-reuse, and D-to-A/B

The probe cycles eight WMMAs per repeat group across two or four accumulator ranges:

| Kernel | Schedule |
|---|---|
| `wmma_dualwave_scheduler_kernel` | 8 dependent WMMAs into one accumulator (`base`) |
| `wmma_indep2_scheduler_kernel` | 8 WMMAs round-robin over 2 accumulators |
| `wmma_indep4_scheduler_kernel` | 8 WMMAs round-robin over 4 accumulators |
| `wmma_indep2_valu_scheduler_kernel` | 2 accumulators, one independent `v_add_f32` after every WMMA |
| `wmma_indep4_valu_scheduler_kernel` | 4 accumulators, one independent `v_add_f32` after every WMMA |
| `wmma_dab_chain_scheduler_kernel` | WMMA writes `v[1:8]`, next WMMA reads `v[1:8]` as A |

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
| `dab` | 128 | 1 | 34.36 | 35.00 | +1.87% |
| `dab` | 512 | 4 | 34.39 | 33.83 | -1.62% |

Deterministic deltas are exact for `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES` on every variant. The D-to-A/B kernel's `v_nop` schedules as a one-cycle VALU instruction and is counted exactly.

Findings:
- Disjoint accumulator ranges do not wait for a 33-cycle RAW. The scoreboard must track each destination VGPR range, never a per-wave "WMMA busy" flag.
- C-reuse is strictly the adjacent same-destination edge through Src2/C. A different destination or any intervening VALU/SALU breaks it.
- D-to-A/B waits for full matrix writeback. The model's 35-cycle non-C-reuse result latency covers the 34.4-cycle hardware slope.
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

Two WMMAs per loop iteration keep the body compact. At `K=32` it is about 292 B and spans three 128 B lines. Fetch wait stays about 20 cycles/group across the sweep because the branch target is retained, so the change in slope with `K` is the VALU admission cost rather than a fetch artifact. The built HSACO is disassembled to confirm WMMA/add order, VOPD pairing, and the absence of compiler-hoisted WMMAs. Source order is never assumed without those barriers.

At four waves/SIMD (`wg-x=512`), cycles per WMMA are:

| K adds/WMMA | VOP2 HW | VOP2 model | VOPD HW | VOPD model |
|---:|---:|---:|---:|---:|
| 0 | 33.05 | 33.33 | - | - |
| 1 | 34.78 | 34.33 | - | - |
| 2 | 35.82 | 35.33 | 34.67 | 34.33 |
| 4 | 38.08 | 37.33 | 35.83 | 35.33 |
| 8 | 42.31 | 41.33 | 37.96 | 37.33 |
| 16 | 50.31 | 49.33 | 42.19 | 41.33 |
| 24 | 58.33 | 57.33 | 46.18 | 45.33 |
| 32 | 66.21 | 65.33 | 50.28 | 49.33 |

The largest error at four waves/SIMD is 2.31%. The marginal cost converges to one shared SIMD cycle per instruction: VOP2 costs about `1.04` cycles per add at `K=32`, and VOPD costs about `1.08` cycles per VOPD instruction (`0.54` per add). The absence of a wide low-slope shadow plateau supports Topology A and does not support Topology B at sustained occupancy. The causal one-cycle VALU charge in the model is the appropriate integer rule.

At one wave/SIMD (`wg-x=128`), `K <= 4` is also within 2.02% of the model. For `K >= 8`, hardware shows a periodic post-issue stall of about 33 cycles after a burst of about eight VALU instructions following a WMMA:

| K | Mode | HW cycles/WMMA | Model | Error |
|---:|---|---:|---:|---:|
| 8 | VOP2 | 53.51 | 41.33 | -22.76% |
| 8 | VOPD | 37.80 | 37.33 | -1.23% |
| 16 | VOP2 | 61.54 | 49.33 | -19.84% |
| 16 | VOPD | 52.89 | 41.33 | -21.85% |
| 32 | VOP2 | 77.63 | 65.33 | -15.84% |
| 32 | VOPD | 61.49 | 49.33 | -19.77% |

ATT attributes the stall to one VALU instruction per burst, not to a second WMMA dependency. At four waves the same instructions are hidden behind other waves' issue, and the linear model holds. This low-occupancy VALU admission/bank behavior is a separate mechanism from WMMA topology. It is recorded as a boundary of the current model, not explained by a wave-count switch. The VOPD bank-conflict probe is the natural follow-up.

### Study 3: Full-occupancy 16-cell baseline

The four base variants (`base`, `valu`, `chain`, `novopd`) were measured at `wg-x = 128, 256, 512, 1024` and `repeat-groups = 256, 1024`. The gate uses $\Delta M = M(1024)-M(256)$ over $\Delta R=768$, which cancels prologue and epilogue noise. Busy-cycle slope errors are:

| Variant | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|
| `base` | -1.19% | -0.69% | +0.27% | +0.70% |
| `valu` | -1.70% | -1.02% | -0.61% | -0.44% |
| `chain` | +0.03% | -1.83% | -1.18% | -0.93% |
| `novopd` | -1.80% | -1.30% | -1.11% | -1.04% |

Deterministic deltas are exact on all 16 cells for `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES`. `SQ_WAVE_CYCLES` slopes are within 1.83% after normalizing by waves per SIMD.

Wait attribution:
- The model has the same dominant counter (`SQ_WAIT_DELAY_ALU` vs `SQ_WAIT_INST_VALU`) as hardware in all 16 cells.
- The sum of the two model waits is within 1.26% of the hardware sum. The individual split remains approximate because the hardware counters overlap one physical stall.
- Instruction fetch wait is 4.0 cycles per wave per iteration in the model against 4.9-5.1 on hardware. The two-line instruction buffer retains the loop target across the backward branch.

`SQ_BUSY_CYCLES` is a per-SIMD busy counter: the model's `cu_busy_cycles` is the busiest SIMD's timeline, so one workgroup per CU aligns without summing across SIMDs. `SQ_WAVE_CYCLES` has a different wave-lifetime boundary, which the slope gate avoids.

### Counter determinism and prologue cancellation

Deterministic instruction and wave counters are exact across repeated fixed-clock collections on the base kernels: `SQ_INSTS_ALL`, VALU, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, SALU, branch, and `SQ_WAVES`. `SQC_ICACHE_HITS` is only `12-23` total per kernel with `SQC_ICACHE_MISSES = 1`. Steady-state loop iterations do not touch the L0I tag arrays despite the approximately 5.4-cycle fetch/redirect bubble.

A single-dispatch `repeat-groups=1024` PMC still includes prologue `s_load` latency (`SQ_WAIT_CNT_LGKM` is `3,989-6,548` wave-cycles on hardware at `wg-x=128`) and epilogue `global_store_b32` drain. Those make `SQ_BUSY_CYCLES`/group 5-22 cycles above the `repeat-groups=65536` steady-state value. The `M(1024)-M(256)` slope cancels both. On RDNA 3.5, `SQ_WAVE_CYCLES = ActiveInstCycles + SQ_WAIT_ANY + SQ_WAIT_INST_ANY`: `SQ_WAIT_ANY` aggregates pre-issue holds (`ATT Idle`) and `SQ_WAIT_INST_ANY` aggregates post-selection admission stalls (`ATT Stall`). In `novopd-128`, `SQ_WAIT_ANY = 305,256` and `SQ_WAIT_INST_ANY = 769,480`, which with `82,084` active cycles sum to `SQ_WAVE_CYCLES = 1,156,820`. Dividing `SQ_WAIT_INST_VALU` by `waves * repeat_groups` matches summed per-instruction ATT `stall` to `<0.5` cycles/iteration: `base-128` `123.88` versus `123.51`, `valu-128` `17.00` versus `17.01`, `chain-128` `0.00` versus `0.00`, and `novopd-128` `187.85` versus `187.38`. The two wait counters overlap one physical stall, so only their sum is gated tightly.

## Timing Model

The validated WMMA path uses one integer-cycle mechanism set:
- Issue. RDNA3.5 decoders pass through in the issue cycle. Every VALU/VOPD occupies one SIMD issue slot. `s_delay_alu` is zero-cycle and resolves its dependency code against the target instruction's current VALU/scalar history.
- WMMA pipe. A four-entry per-SIMD FIFO ahead of the matrix pipe. Admission uses a 33-cycle interval plus one extra cycle every third WMMA (33.33 average). A non-C-reuse consumer waits 35 cycles for writeback.
- VALU charge. Each non-WMMA VALU instruction advances the next WMMA admission by one cycle. The charge is causal: it moves `WMMAPipeReady`, never an already-issued completion.
- C-reuse. The tied C operand of an adjacent same-destination WMMA bypasses the register scoreboard. Zero-cycle specials preserve the edge. A real VALU/SALU breaks it.
- Scoreboard. Per-VGPR-range busy counters, five cycles for ordinary VALU, one for scalar, 35 for non-C-reuse WMMA. D-to-A/B is an ordinary source hazard on the WMMA result range.
- Fetch. 128-byte lines from the 32 KiB L0I into a per-wave buffer. A taken backward branch whose target is in the current or immediately previous line restores the two-line window and charges a five-cycle redirect bubble. Demand fetch records a fetch request. The no-progress cutoff keeps ticking while a fetch, memory return, branch bubble, or WMMA FIFO slot is outstanding.
- Special instructions. `v_nop` decodes as a one-cycle VALU no-op. `s_waitcnt`, `s_waitcnt_depctr`, `s_clause`, `s_setprio`, `s_barrier`, and `s_endpgm` execute in the scheduler.

## Validation Gates

The gate targets steady-state slopes and marginal derivatives, not prologue/epilogue parity. Upstream `gfx942` calibration gates microbenchmarks at `<= 5%` steady-state slope error with CPI-stack sanity checks (`docs/mi300x-v1.1-benchmark-parity.md`). This probe uses a tighter 2.5% cycle-slope gate because the register-only kernel has no memory-system noise in its steady-state loop.

Run:

```bash
go test ./amd/timing/cu/... ./amd/samples/sample/... ./amd/samples/runner/timingconfig/...
golangci-lint run ./... --timeout=10m
python3 ~/tmp/mgpusim/wmma-dualwave-validation/compare_pmc.py
```

The fixed-clock PMC, ATT, and model artifacts live under `~/tmp/mgpusim/wmma-dualwave-validation/` (`pmc`, `pmc-slope`, `pmc-indep`, `pmc-ratio`, `pmc-dab`, `att-matrix`, `att-ratio`, `model-final5`, `model-indep`, `model-ratio`, `model-dab`).

`compare_pmc.py` gates:
- exact deterministic instruction and wave-count deltas,
- busy/wave cycle slopes within 2.5%,
- dominant wait counter and wait-sum error within 15%,
- fetch wait within 1.5 cycles per wave per iteration.

Current result: all gated counters pass. Worst cycle-slope error is 1.83%. Wait-sum error is 1.26%. Fetch wait is 4.0 versus 4.9-5.1.

Each hardware point uses a fixed 1500 MHz clock. The timing command below runs 10 timed launches. When profiling with rocprofv3, profile one timed dispatch:

```bash
./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
  ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 65536 --wg-x 512 --grid-x 1 --warmup 100 --iters 10
```

Use `--warmup 400` at `wg-x=128`, `--warmup 200` at `wg-x=256`, and `--warmup 100` at `wg-x=512, 1024`, and verify the reported SCLK is 1494-1500 MHz. Under `rocprofv3`, profile only the single timed dispatch, not warmup or verification rows. If several dispatches land in one CSV, take the timed-dispatch row explicitly. Split PMC collection into three groups (instruction/wave counts, busy/wave/wait-inst cycles, pre-issue waits and L0I cache) so rocprofv3 does not hit `Error 38`.

## Implementation Status

Implemented and covered by tests:
- `s_delay_alu` resolves each dependency against the wave's VALU/scalar history at target time. It decodes `offset = min(instskip, 5)` and stores the dependency code, so intervening VALU instructions count. Zero-cycle specials preserve WMMA C-reuse.
- RDNA3.5 decoders pass through in the issue cycle. Every VALU/VOPD takes one issue cycle. The MI300X `isFastVALU` two-cycle penalty is off this path.
- The vector decoder queue is limited to one queued instruction per SIMD, with oldest-waiting-wave arbitration (`LastIssueCycle`) and `IssueRotation = false`. This eliminated a real +54%/+114% cross-SIMD prologue-VOPD starvation bug.
- Four-entry per-SIMD WMMA FIFO, 33.33-cycle phase, 35-cycle non-C-reuse latency. The 33.33 phase is the integer representation of the measured multi-wave average. The single-wave/multi-wave latency switch, `WMMAWaves`, and `WMMAPipeDebt` are removed.
- Causal one-cycle VALU pipe charge. `insttracer.go` reports `cu_VOPD_inst_count`, matching `SQ_INSTS_DUAL_VALU_WAVE32`. SMEM is counted separately from SALU, so `SQ_INSTS_SALU` is exact. gfx1151 uses 128 B instruction lines (`Log2CachelineSize = 7`, `InstFetchByteSize = 128`).
- Per-destination scoreboard ranges and C-reuse gating. The D-to-A/B kernel runs and matches hardware within 1.9%.
- Two-line instruction-buffer retention for taken backward branches, including the previous line after the current window advanced. The block-fetch path also retains a buffered target. Fetch wait is now within 1.1 cycles of hardware.
- Demand line fetch records `RecordFetchRequest()`. The scheduler no longer stops the clock while asynchronous fetch, memory, branch, or WMMA work is outstanding.
- The `waveInDelayALURegion` heuristic is removed. Wait attribution checks a full WMMA pipe before an active delay rule, matching the hardware's dominant counter in all 16 cells.
- `v_nop` is decoded and executed as a one-cycle VALU no-op.
- `compare_pmc.py` gates all 16 base cells, deterministic counts, wait split/sum, and fetch wait.

Known boundaries:
- The one-wave `K >= 8` VALU-ratio burst stall is not modeled. At four waves/SIMD the linear one-cycle rule holds within 2.31%. At one wave/SIMD hardware adds a periodic ~33-cycle admission stall. This is a separate VALU FIFO/bank probe, not a WMMA topology switch.
- Cold 128 B L0I miss latency (about 475 cycles) and cross-line prefetch (`wmma_fetch`/frontend probe), VOPD same-bank VGPR conflicts (`valu_bank`), `s_clause`/`s_setprio`/`s_sleep`/`s_wakeup`, `s_waitcnt_depctr` forwarding (`va_sdst`/`va_vcc`/`sa_sdst`), barrier/de-phasing, and prologue `s_load`/kernel-launch dispatch latency (`wmma_launch`/SMEM probes) remain for their own probes.
- Do not carry these WMMA constants into LDS-fed or VMEM-staged kernels until the `load-use-delay-probe` and `load-wmma-dualwave-scheduler` gates also pass.

## Correctness and Benchmark Commands

Build and run the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 2 --wg-x 256 --grid-x 2 --warmup 1 --iters 1
```

Run the simulator functional check (the probe calls `EnableVerification()` itself):

```bash
go run ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 \
  -repeat-groups 2 -wg-x 256 -grid-x 2
```

Select a study in hardware with `--indep2`, `--indep4`, `--indep2-valu`, `--indep4-valu`, `--valu-ratio K --ratio-vop2`, `--valu-ratio K --ratio-vopd`, or `--dab`. In the simulator pass the matching kernel symbol, for example `-kernel wmma_ratio_vop2_k8_scheduler_kernel` or `-kernel wmma_dab_chain_scheduler_kernel`.
