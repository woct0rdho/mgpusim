# Load-Use Delay Microkernel

## Purpose

This microkernel measures the delay between `global_load_b128` and its consumers. It separates dependency latency from unrelated VALU work by providing dependent and independent first-consumer variants.

It isolates:
- VMEM result-ready latency
- register-scoreboard behavior
- explicit `s_waitcnt vmcnt(0)` and dependency-counter waits
- independent work that can hide load latency
- interference from peer VALU waves
- the distinction between load completion and first dependent use

## Attention-driven extension

The attention target needs a per-wave in-flight tracker and counted waits, not only the first-consumer delay. Extend this probe with `s_waitcnt vmcnt(N-1)` sweeps to find the per-wave knee, staging bursts at four load waves, and consumers at the occupancy the attention kernel uses (2, 4, or 8 waves per SIMD). Do not assume the synthetic load-wave threshold is universal. Confirm it in attention-shaped staging before using it as a model gate.

## Location

- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/load_use_delay_probe.hip.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/load_use_delay_probe/main.go`
- Build script: `amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/build.sh`

## Parameters

- `consumer`:
  - `dependent`: the first consumer depends on the loaded vector
  - `independent`: independent work occurs before the mandatory later load consumers
- `load-mask`: waves that execute the VMEM sequence
- `valu-mask`: disjoint peer waves that execute VALU filler work
- `repeat-groups`: repeated measurement groups
- `loads-per-group`: load sequences per group in the latency kernel
- `burst-loads`: `0`, `1`, `2`, `4`, `8`, or `16`. `>0` selects the burst kernel, which issues that many loads back-to-back before one `s_waitcnt vmcnt(0)` and then consumes all of them
- `pre-use-filler-ops`: supported values `0`, `4`, `8`, `12`, `16`, `24`, `32`, `48`, `64`
- `post-use-filler-ops`: supported values `0`, `64`

The kernel records cycle-related fields, checksums, and arithmetic sinks for each wave.

## Current Functional Status

- Hardware verifies non-zero cycle samples for active load waves.
- Hardware and the functional emulator verify load-wave checksums.
- Hardware and the functional emulator verify arithmetic sinks for load, VALU-peer, and idle waves.
- The stronger sink check exposed and fixed an RDNA 3.5 VOP2 opcode collision where `v_xor_b32` was decoded as legacy `v_subb_u32`.
- Dynamic filler selection exposed and fixed 64-bit scalar operand widths and wave32 comparison-destination widths.
- Final functional matrix passed on both hardware and the emulator: 2 consumer modes, 9 pre-use filler counts, 2 post-use filler counts, `load-mask=0x55`, `valu-mask=0xaa`. 36 hardware cases and 36 emulator cases.

### Functional limitation

Functional `s_getreg_b32` still returns zero for shader-cycle and related architectural timing registers, so the simulator's probe cycle fields remain zero. The timing gate compares hardware per-wave probe cycles against the simulator's `WavefrontState.total_wave_cycles`/`vmem_wait` metrics, not the simulator's probe cycle fields.

## Timing Findings

Hardware measurements use a fixed 1500 MHz clock, `repeat-groups=256`/`1024`, `load-mask` selecting 1/2/4/8 active waves, `valu-mask=0`, and five timed launches after 200 warmup launches.

### Per-load latency

With no filler, the dependent consumer measures:

| Loads per group | Active waves | HW cycles/load | HW `vmcnt` wait/load | HW `vdst` wait/load |
|---:|---:|---:|---:|---:|
| 1 | 1 | 624.4 | 366.2 | 8.0 |
| 1 | 2 | 624.1 | 366.7 | 8.0 |
| 1 | 4 | 625.7 | 367.3 | 8.0 |
| 1 | 8 | 639.8 | 369.9 | 8.0 |
| 2 | 1 | 585.5 | 366.9 | 8.0 |
| 2 | 4 | 586.9 | 368.2 | 8.0 |
| 2 | 8 | 606.3 | 370.2 | 8.0 |
| 4 | 1 | 566.3 | 366.5 | 8.0 |
| 4 | 4 | 564.5 | 366.3 | 8.0 |
| 4 | 8 | 584.1 | 370.2 | 8.0 |

The per-load difference between loads-per-group values is group-clock overhead (about 20-40 cycles/group), not a change in load latency. The per-load wait itself is essentially constant.

Working-set sweep at one wave and one load per group:

| Working set | Repeat groups | Cycles/load | `vmcnt` wait/load |
|---:|---:|---:|---:|
| 128 KiB | 256 | 624.8 | 366.8 |
| 512 KiB | 1024 | 624.4 | 366.4 |
| 2 MiB | 4096 | 624.5 | 366.5 |
| 8 MiB | 16384 | 624.5 | 366.5 |
| 64 MiB | 131072 | 790.3 | 532.3 |

Up to 8 MiB the load is L2/MALL-resident: the probe measures the L2/MALL-hit return path, not DRAM. The 8 MiB point exceeds the modeled 2 MiB L2 but still fits the 32 MiB MALL. The 64 MiB point is a DRAM bin: hardware rises to 790.3 cycles/load and 532.3 `vmcnt` wait/load. The current model gives 631.3 cycles/load and 393 `vmem` wait/load for the same bin, so DRAM latency is not yet calibrated and is not part of the gate.

### Burst Loads

The burst kernel issues `N` loads back-to-back before one `vmcnt(0)` wait. The checksum consumes every loaded vector, so no load is dead-code eliminated. The compiler is prevented from reading loaded values before the wait with an opaque zero token, and the HSACO is checked to have all `N` loads before the measured `s_waitcnt`.

One active wave, `repeat=256`:

| Burst loads | HW group cycles | HW cycles/load | HW `vmcnt` wait/load | Model cycles/load |
|---:|---:|---:|---:|---:|
| 1 | 103,604 | 404.7 | 366.7 | 416.2 |
| 2 | 106,870 | 208.7 | 187.7 | 214.6 |
| 4 | 109,421 | 106.9 | 95.4 | 114.0 |
| 8 | 113,987 | 55.7 | 48.9 | 65.5 |
| 16 | 122,426 | 29.9 | 25.5 | 42.7 |

Partial waits (`vmcnt(K)`) leave K requests outstanding. One active wave:

| Burst loads | Keep | HW cycles/load | HW `vmcnt` wait/load | Model cycles/load | Model `vmem` wait/load |
|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 55.9 | 48.9 | 65.5 | 38.3 |
| 8 | 2 | 55.5 | 47.9 | 64.6 | 38.3 |
| 8 | 4 | 55.5 | 46.9 | 64.6 | 38.3 |
| 8 | 6 | 55.5 | 45.4 | 64.6 | 38.3 |
| 16 | 0 | 30.0 | 25.5 | 42.7 | 20.1 |
| 16 | 4 | 29.8 | 24.5 | 42.3 | 20.1 |
| 16 | 8 | 29.8 | 23.5 | 42.3 | 20.1 |
| 16 | 12 | 29.9 | 22.5 | 42.3 | 20.1 |

The partial wait changes hardware wait by only about one cycle per kept request, and total cycles stay flat: the tail requests complete almost together. The model does not respond to the keep count because its result-ready interval dominates. Neither shape shows a hard per-wave in-flight knee through 16 outstanding loads.

The model matches N1/N2 within about 3% and N4 within 7%, but overpredicts high-depth issue/return overlap: +18% at 8 loads and +43% at 16 loads at one wave. The model's `vmem_wait` column above is only the `s_waitcnt` state: it excludes `vmem_wait_global_load_b128`, which is 6.1 cycles/load at 8 loads and 6.6 at 16. Total model VMEM wait is therefore about 44.4 at 8 and 26.7 at 16. The hardware column is the first partial wait (48.9 and 25.5). The final drain is additional and is not included there.

The error grows with active waves: at 8 active waves and 16 loads, hardware is 30.4 cycles/load while the model is 74.8. A diagnostic run with a 256 KiB L1V reduces the model's VMEM wait further but still leaves a large non-VMEM residual. The consumer-isolation controls below show that residual is dominated by scalar/special issue, not VMEM or VALU arithmetic.

The 9-cell gate still passes after the in-order queue and the 32 KiB L1V were added. The queue alone left the high-depth values unchanged. The 32 KiB L1V reduced one-wave/16-load model cycles from 46.1 to 42.7 and eight-wave/16-load from 92.4 to 74.8. The queue is necessary for ordering but is not sufficient for the high-depth fit.

### Consumer Isolation

`--burst-consume` separates the load path from the consumer:

| Consumer | 1 wave, hardware | 8 waves, hardware | Model 1 wave | Model 8 waves |
|---|---:|---:|---:|---:|
| no consumer VALU | 29.7 | 30.1 | 34.4 | 62.8 |
| checksum | 30.0 | 30.4 | 42.7 | 74.8 |
| four independent accumulators | 29.1 | 29.6 | 41.7 | 72.5 |

These are separate compile-time kernels, so the checksum baseline is unchanged. Hardware is nearly flat from one to eight waves in all three modes. The model grows by 28 cycles/load with no consumer VALU and by 32 with the checksum. The extra is almost all scalar/special issue. The checksum itself costs about 0.3 hardware and 8.3 model cycles/load at one wave. Both the consumer arithmetic and the scalar/special issue path are over-modeled. Issue is the larger error.

### Determinism

- Instruction and wave counts are fixed by the code and masks.
- Repeated fixed-clock runs of the 8-wave, 4-load case gave `598,766` and `598,935` cycles per wave (0.03% spread).
- The probe's five-launch average is stable well below the 2.5% gate. Cold/warm cache state must still be held fixed per cell.
- The 20-bit shader-cycle counter wraps on long runs. The probe now takes a modular delta per repeat group and sums those deltas, so `repeat=1024` with 2/4 loads no longer aliases.

## Timing Model and Evidence Status

The modeled VMEM path currently consists of:
- a 6-stage vector-memory instruction pipeline.
- a 10-stage, 1-transaction-wide issue pipeline.
- an 8-entry transaction output buffer.
- up to 4 instruction executions and 16 sends per cycle.
- a 512-transaction per-CU in-flight limit.
- per-wave `OutstandingVectorMemAccess` / `OutstandingScalarMemAccess` counters.
- `s_waitcnt` comparisons against `VMCNT`/`LKGMCNT`.
- a newly added `VMemResultLatency` between the memory response and `s_waitcnt` release.
- `s_waitcnt_depctr va_vdst` latency, now 8 cycles.

The initial calibration sets `VMemResultLatency = 135` cycles for gfx1151. The cache/queue path supplies the remainder of the measured 366-cycle `vmcnt` wait.

| Part | Evidence status |
|---|---|
| Checksums, sinks, masks, functional behavior | Rigorous. 36 hardware + 36 emulator cases |
| 366-cycle L2/MALL-resident `vmcnt` wait, 8-cycle `vdst` wait | Direct hardware probe measurement. Constant over 128 KiB-8 MiB and 1/2/4 waves |
| Per-load cycle slope across repeat counts | Hardware repeatability 0.03%. Model gated at 2.5% |
| `VMemResultLatency = 135` | Calibrated from the measured 366-cycle wait and the existing cache path. It is a platform parameter, not an ISA constant |
| 6/10-stage pipelines, 1-wide transactions, 8-entry buffer, 512-transaction limit | Inherited placeholders. Not yet validated against hardware |
| Per-wave in-flight tracker | Partially modeled. `OutstandingVectorMemAccess` counts instructions and loads now enter an issue-ordered return queue. There is no measured per-wave in-flight limit, and the burst probe cannot rule out an issue-side knee |
| Per-CU VMEM issue port | Not explicit. Transaction width 1 and the send loop approximate it |
| Shared in-order return queue across waves | Partially modeled. Two per-CU-half queues (SIMD 0/2 and 1/3) release loads in issue order. The scope, request ordering, and partial-wait behavior still need hardware wave-X/wave-Y validation |
| Cache hierarchy | 32 KiB L1V for the logical WGP, 2 MiB L2, ideal 100-cycle DRAM. No explicit GL1/MALL, sector behavior, or bandwidth model |
| Load clauses, priority, store/atomic acknowledgement | Not modeled |

## Workload Coverage: Done and Remaining

### Phase 1: first-use and cache state

Done:
- One active wave, dependent consumer, no filler.
- L2/MALL-resident working sets at 128 KiB, 512 KiB, 2 MiB, and 8 MiB.
- One 64 MiB DRAM point.

Remaining:
- Dependent/independent filler sweep at timing precision.
- Warm vs cold cache state as separate cells.
- DRAM-bin calibration. The 64 MiB point is measured but not modeled.

### Phase 2: outstanding depth and counted waits

Done:
- Burst kernels with 1, 2, 4, 8, and 16 back-to-back loads.
- Partial waits for 8 loads (`keep 2/4/6`) and 16 loads (`keep 4/8/12`).
- Checksums and sinks for all burst/partial kernels.
- Finding: no hard per-wave knee through 16 outstanding loads. Tail requests drain almost together.

Remaining:
- 32-load and 6-bit VMcnt limits.
- Mixed load/VALU traffic and flat dual-counter (`VMCNT`/`LKGMCNT`) behavior.
- A burst shape that separates several independent address streams.

### Phase 3: occupancy, peers, and placement

Done:
- Sequential loads at 1, 2, 4, and 8 active load waves.
- 8-wave cells recorded as diagnostic where high-depth overlap fails.

Remaining:
- Peer VALU waves (0, 2, 4, 8, 16).
- Same SIMD, same CU/different SIMD, other CU of the WGP, other WGP.
- `grid-x = 1` vs `grid-x = 20`.

### Phase 4: controls and integration

Done:
- `s_waitcnt_depctr va_vdst(0)` latency measured at 8 cycles and modeled.

Remaining:
- Other `s_waitcnt_depctr` variants.
- Load clauses, `s_clause` lengths, `s_setprio`, `s_sleep`/`s_wakeup`.
- b128/b64/b32, flat vs buffer, coalesced vs split/strided/divergent addresses.
- Store/atomic acknowledgement (`VScnt`) and a separate store probe.
- Validation inside load/WMMA and FP16 matmul workloads.

## Practical Exit Gate

Use the same structure as the WMMA microkernel: fixed clock, delta slopes, deterministic counts, and wait attribution:
- Hardware: fixed 1500 MHz, 200 warmup launches, five timed launches, one timed dispatch for PMC/ATT.
- Slope: `(M(1024) - M(256)) / (768 * loads_per_group)`, per active wave.
- Gated cells: 1, 2, and 4 active load waves * 1, 2, 4 loads per group (9 cells).
- Cycle-slope gate: 2.5%.
- `vmcnt` wait level: model per-load VMEM wait within 15% of hardware. This is a level gate because the wait is constant across repeat counts.
- Deterministic counts: load/VALU/SALU/branch/wave counts exact.
- 8 active waves are diagnostic until the shared return/port path is modeled. The 8-wave, 1-load case already passes. 8-wave 2/4-load cases expose the missing shared-resource effect.

## Current Gate Result

Run the gate with:

```bash
python3 ~/tmp/mgpusim/load-use-validation/compare_load_use.py
```

The hardware logs are `~/tmp/mgpusim/lu-hw-*.log` and `lu-hw-r1024-*.log`. The model artifacts are under `~/tmp/mgpusim/load-use-model-slope/`.

The initial 9-cell gate passes:

| Active waves | Loads/group | HW cycles/load | Model | Error |
|---:|---:|---:|---:|---:|
| 1 | 1 | 624.39 | 630.38 | +0.96% |
| 1 | 2 | 585.46 | 578.90 | -1.12% |
| 1 | 4 | 566.34 | 553.60 | -2.25% |
| 2 | 1 | 624.08 | 631.54 | +1.20% |
| 2 | 2 | 585.56 | 579.74 | -0.99% |
| 2 | 4 | 566.32 | 554.26 | -2.13% |
| 4 | 1 | 625.70 | 631.88 | +0.99% |
| 4 | 2 | 586.94 | 580.40 | -1.11% |
| 4 | 4 | 564.51 | 554.59 | -1.76% |

Worst cycle-slope error is 2.25%. Model `vmcnt` wait level is +0.85% to +7.52% across the gated cells. Diagnostic 8-wave cells: 1 load -0.87%, 2 loads -4.08%, 4 loads -4.93%.

## Model Review and Implementation Plan

The passing gate covers one workgroup in WGP mode, a contiguous `b128` stream, and sequential waits after 1/2/4 loads. It is a regression baseline, not a validated model of multi-wave VMEM or load/WMMA overlap.

### Findings

- Shared in-order completion is now partially modeled. Vector loads get a sequence number when admitted. Results release through two independent queues, one for each hardware CU half of the modeled WGP (SIMD 0/2 and SIMD 1/3). This fixes the basic out-of-order release bug, but the queue scope and the per-request ordering still need a hardware wave-X/wave-Y test.
- The completion queue alone does not explain high-depth error. With the queue and the 32 KiB L1V, one-wave, 16-load model cycles are 42.7 versus 29.9 hardware, and eight-wave, 16-load is 74.8 versus 30.4. The model's `vmem_wait` for one wave is 20.1 plus 6.6 in `vmem_wait_global_load_b128`. Hardware waits 25.5. The VMEM wait is close, but the non-VMEM issue path is not.
- The wait metrics are not the same quantity. Hardware accumulates only the first partial `s_waitcnt` in the burst kernel. The model's `WavefrontState.vmem_wait` is only the `s_waitcnt` state and excludes `vmem_wait_global_load_b128`. Burst tables must state which wait they use and should compare the sum when claiming total VMEM wait.
- The VMEM port and tracker remain placeholders. The transaction pipeline is one-wide, the output buffer is eight entries, the per-CU limit is 512 transactions, and the send loop's 16 attempts do not make the port 16-wide. There is no explicit per-wave limit or cross-wave arbitration.
- The high-depth residual is now attributable to issue bandwidth, not primarily VALU. Separate compile-time burst-consumer kernels show that, with no consumer VALU at all, hardware is 29.7 cycles/load at one wave and 30.1 at eight, while the model is 34.4 and 62.8. At eight waves the model's extra time is almost entirely `issue_wait_scalar` (15.6) and `issue_wait_special` (9.5). At one wave those are 0.0/0.1. The VALU checksum adds about 0.3 hardware and 8.3 model cycles/load at one wave, so the consumer arithmetic is also over-modeled, but issue is the larger error. The problem is the model's scalar/special issue path under two waves per SIMD.
- Wait/store/depctr coverage is still incomplete. SOPK `s_waitcnt_vscnt`, `s_waitcnt_vmcnt`, `s_waitcnt_expcnt`, and `s_waitcnt_lgkmcnt` now decode their 6-bit counts and the timing scheduler evaluates the first three against vector, scalar, and store counters. Export completion is still a zero-count placeholder. Flat global loads increment both vector and scalar outstanding counters. `s_waitcnt_depctr` handles only `va_vdst(0)` with a fixed eight-cycle drain.
- The cache hierarchy is not yet a matmul/attention model. The platform now uses a 32 KiB L1V for the logical WGP, a 2 MiB L2, and ideal 100-cycle DRAM. It has no L0V, GL1, MALL, sector-level coalescing, bandwidth model, or per-level result latency. The sequential gate can pass because the fixed 135-cycle tail absorbs the wrong miss behavior.
- The topology scope must stay explicit. A logical timing CU is a WGP with four SIMD32 units. That matches the current WGP-mode workgroup but not CU mode or the two independent CU memory paths in one WGP.

### Implemented in this phase

- Added issue-order sequence numbers to vector loads.
- Added two in-order VMEM return queues per logical CU, partitioned by hardware CU half (`SIMD 0/2` and `SIMD 1/3`).
- Delayed result release now waits for the oldest incomplete load in the same partition, rather than releasing every response that happens to arrive.
- Kept zero-latency release behavior and existing checkpoint/test paths.
- Decoded the literal-count SOPK wait variants and added timing checks for VMCNT, LGKMCNT, VSCNT, and EXPCNT. Stores now have a separate outstanding counter. The dynamic SGPR-operand form is still unsupported.
- Raised the gfx1151 L1V from 16 KiB to the hardware WGP-sized 32 KiB.
- Added `--burst-consume` modes: `0` checksum, `1` load-only (values kept live without a VALU chain), and `2` four independent accumulators. These separate VMEM return, issue, and VALU-consumer costs.
- Added a second scalar issue pipeline for the gfx1151 logical WGP, matching the two hardware CUs. This reduced eight-wave `issue_wait_scalar` from 12.1 to 11.1, but did not remove the special-issue residual.
- Re-ran the 9-cell gate: it still passes, worst slope 2.25%. Diagnostic eight-wave 2/4-load cells remain -4.08%/-4.93%. The 32 KiB L1V lowered the high-depth burst residual but did not close it.

### Remaining implementation order

- Fix the scalar/special issue path first. The model represents one WGP with four SIMD but only one scalar unit and one special-issue path. Hardware has two CUs per WGP. A dedicated issue probe or a partitioned two-CU model must establish the correct SALU, branch, special, and VMEM issue counts before more VMEM tuning.
- Validate the queue scope and order with wave-X/wave-Y placement tests and partial waits. Add a shared WGP scope only if hardware shows it.
- Make the per-CU VMEM issue port explicit: transaction width, output-buffer depth, per-wave in-flight limit, and cross-wave arbitration.
- Add a model counter for the exact hardware wait interval and add one-wave N8/N16 and eight-wave N8/N16 cells to the gate.
- Add L0V/GL1/L2/MALL/DRAM bins and sector/coalescing behavior.
- Finish store acknowledgement/atomics, the export path, flat dual-counter behavior, and the remaining depctr masks.
- Add multi-CU, CU/WGP-mode, and bf16 WMMA coverage before matmul/attention.

### Proposed new microkernel: issue-scale probe

The load-use probe has now done its main job for VMEM. The largest remaining error is scheduler issue bandwidth. A focused `issue_scale_probe` is worth adding before load-WMMA:
- one workgroup in WGP mode, 1-8 active waves, two waves per SIMD.
- configurable SALU-only, special-only (`s_waitcnt`/`s_clause`/`s_delay_alu`), branch-only, and VALU-only loops.
- no global memory in the first matrix.
- the same loop at 1/2/4/8 waves and in CU mode.
- counters: `SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, `SQ_WAIT_INST_SCA`, `SQ_WAIT_INST_VALU`, `SQ_INSTS_SALU`, `SQ_INSTS_VALU`, and ATT issue timelines.

The decisive comparison is whether the hardware issue cost stays flat from one to two waves per SIMD for SALU and special instructions. If it does, the model must instantiate two scalar/branch/special issue paths (or explicitly model a WGP with two CUs), not merely add VALU credits.

## Done

- Functional matrix: 36 hardware + 36 emulator cases with exact checksums and sinks.
- `global_load_b128` L2/MALL-resident return: 366-367 cycles `vmcnt` wait, 8 cycles `vdst` wait.
- Per-load slope repeatability: 0.03%.
- Initial 9-cell gate: 1/2/4 active waves, 1/2/4 loads per group, worst cycle-slope error 2.25%.
- Burst probe: 1/2/4/8/16 loads, with full and partial `vmcnt` waits.
- 64 MiB DRAM reference point: 790.3 hardware cycles/load.
- Model mechanisms: `VMemResultLatency = 135`, 8-cycle `s_waitcnt_depctr` delay, and the fixed 20-bit shader-cycle wrap.

## Remaining Work

- Validate the two-partition in-order VMEM return queue against hardware: same SIMD, same CU, other CU, other WGP, partial waits, and wave-X/wave-Y ordering. Add a shared WGP scope only with evidence.
- Make the per-CU VMEM issue port and per-wave in-flight tracker explicit. Measure transaction width, output-buffer depth, per-wave limit, and cross-wave arbitration. Replace the one-wide/8-entry/512-transaction placeholders.
- Fix the scalar/special issue path under two waves per SIMD. Hardware no-consumer cycles are 29.7 at one wave and 30.1 at eight. The model is 34.4/62.8, with `issue_wait_scalar` 15.6 and `issue_wait_special` 9.5 per load at eight waves. This is the dominant residual, not VALU (VALU adds about 0.3 hardware versus 8.3 model cycles/load at one wave).
- Add the proposed `issue_scale_probe` for SALU/special/branch/VALU issue at 1/2/4/8 waves, then model the two hardware CUs per WGP explicitly.
- Fix wait accounting: add a model counter for the exact hardware wait interval, distinguish total VMEM wait from the first partial wait, and add one-wave/eight-wave N8/N16 cells to the gate.
- Calibrate L0V/GL1/L2/MALL/DRAM latency and bandwidth, sector/coalescing behavior, and the 64 MiB DRAM point. Do not reuse the 135-cycle result latency across bins.
- Finish store acknowledgement/atomics, the EXPCNT/export path, flat dual-counter behavior, and the remaining `s_waitcnt_depctr` masks.
- Add CU/WGP-mode and multi-CU topology coverage, plus bf16 WMMA variants needed by attention.

## Correctness Test

Build the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/build.sh
```

Run a small hardware check:

```bash
./amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/build/load_use_delay_probe \
  --consumer dependent \
  --load-mask 0x55 --valu-mask 0xaa \
  --repeat-groups 2 --loads-per-group 2 \
  --pre-use-filler-ops 8 --post-use-filler-ops 64 \
  --warmup 1 --iters 1
```

Run the matching functional-emulator check:

```bash
go run ./amd/tests/deterministic/gfx1151/load_use_delay_probe \
  -disable-rtm -arch rdna35 -verify \
  -consumer dependent \
  -load-mask 0x55 -valu-mask 0xaa \
  -repeat-groups 2 -loads-per-group 2 \
  -pre-use-filler-ops 8 -post-use-filler-ops 64
```

Run a burst-depth check:

```bash
./amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/build/load_use_delay_probe \
  --burst-loads 8 --load-mask 0x01 --valu-mask 0 \
  --repeat-groups 2 --warmup 1 --iters 1
```

For the full correctness matrix, run both consumer modes across:

```text
pre-use-filler-ops:  0 4 8 12 16 24 32 48 64
post-use-filler-ops: 0 64
```
