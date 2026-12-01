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
| 1 | 103,604 | 404.7 | 366.7 | 407.3 |
| 2 | 106,870 | 208.7 | 187.7 | 212.6 |
| 4 | 109,421 | 106.9 | 95.4 | 113.0 |
| 8 | 113,987 | 55.7 | 48.9 | 66.5 |
| 16 | 122,426 | 29.9 | 25.5 | 45.8 |

Partial waits (`vmcnt(K)`) leave K requests outstanding. One active wave:

| Burst loads | Keep | HW cycles/load | HW `vmcnt` wait/load | Model cycles/load | Model `vmem` wait/load |
|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 55.9 | 48.9 | 67.0 | 39.8 |
| 8 | 2 | 55.5 | 47.9 | 66.2 | 39.8 |
| 8 | 4 | 55.5 | 46.9 | 66.1 | 39.8 |
| 8 | 6 | 55.5 | 45.4 | 66.1 | 39.8 |
| 16 | 0 | 30.0 | 25.5 | 46.1 | 23.4 |
| 16 | 4 | 29.8 | 24.5 | 45.7 | 23.4 |
| 16 | 8 | 29.8 | 23.5 | 45.6 | 23.4 |
| 16 | 12 | 29.9 | 22.5 | 45.6 | 23.4 |

The partial wait changes hardware wait by only about one cycle per kept request, and total cycles stay flat: the tail requests complete almost together. The model does not respond to the keep count because its result-ready interval dominates. Neither shape shows a hard per-wave in-flight knee through 16 outstanding loads.

The model matches the low-depth burst cases, but overpredicts high-depth issue/return overlap: +19% at 8 loads and +53% at 16 loads at one wave. The error grows with active waves: at 8 active waves and 16 loads, hardware is 30.4 cycles/load while the model is 92.4. A diagnostic run with a 256 KiB L1V reduces the model's VMEM wait to about 18 cycles/load but leaves the total near 79, so the remaining residual is not just VMEM capacity. It is dominated by the model's VALU issue/writeback path under two waves per SIMD. This is the main remaining load-use model gap.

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
| Per-wave in-flight tracker | Not modeled. The current counter is a per-wave count. Burst and partial-wait matrices overlap up to 16 loads and show no hard knee. The model's high-depth shared-path behavior is too pessimistic |
| Per-CU VMEM issue port | Not explicit. Transaction width 1 and the send loop approximate it |
| Shared in-order return queue across waves | Not modeled. This is the likely cause of the 8-wave high-depth residual and the burst 8-wave overprediction |
| Cache hierarchy | Placeholder 16 KiB L1V, 2 MiB L2, ideal 100-cycle DRAM. No L0V/GL1/MALL |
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
| 2 | 2 | 585.56 | 579.87 | -0.97% |
| 2 | 4 | 566.32 | 554.26 | -2.13% |
| 4 | 1 | 625.70 | 632.98 | +1.16% |
| 4 | 2 | 586.94 | 580.94 | -1.02% |
| 4 | 4 | 564.51 | 554.08 | -1.85% |

Worst cycle-slope error is 2.25%. Model `vmcnt` wait level is +0.85% to +7.52% across the gated cells. Diagnostic 8-wave cells: 1 load +0.48%, 2 loads -3.80%, 4 loads -4.69%.

## Done

- Functional matrix: 36 hardware + 36 emulator cases with exact checksums and sinks.
- `global_load_b128` L2/MALL-resident return: 366-367 cycles `vmcnt` wait, 8 cycles `vdst` wait.
- Per-load slope repeatability: 0.03%.
- Initial 9-cell gate: 1/2/4 active waves, 1/2/4 loads per group, worst cycle-slope error 2.25%.
- Burst probe: 1/2/4/8/16 loads, with full and partial `vmcnt` waits.
- 64 MiB DRAM reference point: 790.3 hardware cycles/load.
- Model mechanisms: `VMemResultLatency = 135`, 8-cycle `s_waitcnt_depctr` delay, and the fixed 20-bit shader-cycle wrap.

## Remaining Work

- Calibrate the shared per-CU VMEM/VALU issue and return path. It is the remaining high-depth failure: 8-wave/16-load hardware is 30.4 cycles/load versus a model 92.4. The diagnostic larger-L1 run shows the residual is dominated by VALU issue/writeback under two waves per SIMD, not VMEM capacity alone.
- Re-open the diagnostic 8-wave, 2/4-load sequential cells and the high-depth burst cells after that path is modeled.
- Calibrate the cache hierarchy (L0V/GL1/L2/MALL) and the 64 MiB DRAM bin. Do not reuse the 135-cycle result latency across bins.
- Add the Phase 3 peer/placement matrix and the Phase 4 control/store matrix.
- Keep the 9-cell gate as the regression baseline and revalidate after each structural change.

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
