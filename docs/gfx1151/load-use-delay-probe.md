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

## Scope Boundary

This microkernel owns single-WGP `global_load_b128` request, return, and load-use dependency timing: `SEG=GLOBAL` vs `SEG=FLAT` counter rules, one-cycle wave VMEM issue, two per-CU VMEM ports (`CU 0 = SIMD 0/2`, `CU 1 = SIMD 1/3`), two 32 KiB per-CU L0V caches, the unified 128 B/four-block demand-fetch path, dependent/independent VALU hiding, burst depth (`N = 1..16`), partial `vmcnt(K)` waits across `1..8` waves, and in-dispatch ring reuse.

All microkernels run under one default `-gpu gfx1151` configuration: no per-benchmark flags. Off-WGP GL1/GL2/MALL/DRAM bandwidth and the remaining high-depth burst/ring-capacity calibration stay in `cache-hierarchy-bw-probe.md`. WGP front-end/priority/prefetch scaling, LDS banking/fragments, and VMEM+LDS+WMMA overlap live in their own microkernels (see `plan.md`).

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
- `ring-loads`: `0`, `16`, `32`, `64`, or `128` vectors per wave (`8, 16, 32, 64 KiB` per wave). Nonzero wraps repeat-group addresses within one dispatch so L0V state survives across groups. Wired for `burst-loads=1`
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
| 1 | 1 | 533.8 | 367.0 | 8.0 |
| 1 | 2 | 533.9 | 367.1 | 8.0 |
| 1 | 4 | 534.8 | 367.8 | 8.0 |
| 1 | 8 | 544.3 | 368.7 | 8.0 |
| 2 | 1 | 495.5 | 367.0 | 8.0 |
| 2 | 4 | 496.0 | 367.8 | 8.0 |
| 2 | 8 | 503.2 | 368.7 | 8.0 |
| 4 | 1 | 477.0 | 366.8 | 8.0 |
| 4 | 4 | 479.4 | 368.3 | 8.0 |
| 4 | 8 | 483.2 | 368.1 | 8.0 |

The per-load difference between loads-per-group values is group-clock overhead (about 20-40 cycles/group), not a change in load latency. The per-load wait itself is essentially constant.

Working-set sweep at one wave and one load per group:

| Working set | Repeat groups | Cycles/load | `vmcnt` wait/load |
|---:|---:|---:|---:|
| 128 KiB | 256 | 534.0 | 367.0 |
| 512 KiB | 1024 | 533.5 | 366.5 |
| 2 MiB | 4096 | 533.4 | 366.4 |
| 8 MiB | 16384 | 533.6 | 366.6 |
| 64 MiB | 131072 | 790.3 | 532.3 |

Up to 8 MiB the single-pass stream misses L0V, GL1, and GL2 (`GL2C_HIT = 35`, `GL2C_MISS = 1,030` across `1,024` 128 B lines at `repeat=256` even after 200 warmup dispatches) and hits the coherent 32 MiB MALL: HSA AQL system-scope acquire fences invalidate non-coherent L0V/GL1/GL2 at launch boundaries on the APU while memory-side MALL stays warm, and each wave touches each line only once per dispatch. Thus `366.5` cycles is cold L0V/GL1/GL2 -> warm 32 MiB MALL hit latency, not L0V or GL2 hit latency.

The 64 MiB point exceeds the 32 MiB MALL and measures LPDDR5X DRAM (`532.3` `vmcnt` wait/load). Full DRAM bandwidth/controller calibration is deferred to `cache-hierarchy-bw-probe.md`.

### Burst Loads

With compiler-inserted per-value waits removed, one-wave hardware N=1/2/4/8/16 is `428.0 / 224.4 / 119.7 / 67.0 / 40.6` cycles/load (`367.0 / 187.9 / 95.4 / 48.9 / 25.5` `vmcnt` wait/load). Eight-wave hardware is `429.8 / 221.6 / 120.6 / 67.7 / 41.4` cycles/load. The model matches the low-depth cells but still overpredicts 8-wave N=8/16 because the off-WGP MALL/DRAM bandwidth path is not modeled.

### Determinism

- Instruction and wave counts are fixed by the code and masks.
- Repeated fixed-clock runs of the 8-wave, 4-load case gave `598,766` and `598,935` cycles per wave (0.03% spread).
- The probe's five-launch average is stable well below the 2.5% gate. Cold/warm cache state must still be held fixed per cell.
- The 20-bit shader-cycle counter wraps on long runs. The probe now takes a modular delta per repeat group and sums those deltas, so `repeat=1024` with 2/4 loads no longer aliases.

## Structural Model and Gate Results

The gfx1151 timing model now has two physical-CU vector paths. Each has its own 32 KiB `writethroughcache` L0V, `L1VROB` (1024 entries), address translator, TLB, and transaction pipeline. The CU exposes two vector ports and routes `SIMD 0/2` and `SIMD 1/3` separately. `VMemResultLatency` is zero on `ComputeUnit`. The warm-MALL tail is the post-L2 `idealmemcontroller` latency. The unified front end uses a 128 B, four-block demand-fetch window, one-cycle VMEM instruction staging, and `SCCToBranchCycles = 7`.

Load-use 9-cell gate (hardware fixed at 1500 MHz. Model default `-gpu gfx1151`):

| Active waves | Loads/group | HW cycles/load | Model | Error | Model wait/load | HW wait/load |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 533.81 | 521.38 | -2.33% | 367.59 | 367.04 |
| 1 | 2 | 495.52 | 489.40 | -1.23% | 367.59 | 367.04 |
| 1 | 4 | 476.97 | 474.06 | -0.61% | 363.19 | 366.75 |
| 2 | 1 | 533.85 | 523.27 | -1.98% | 365.05 | 367.07 |
| 2 | 2 | 495.47 | 490.82 | -0.94% | 365.05 | 367.07 |
| 2 | 4 | 476.97 | 475.70 | -0.27% | 362.89 | 366.64 |
| 4 | 1 | 534.80 | 527.14 | -1.43% | 363.46 | 367.77 |
| 4 | 2 | 495.96 | 492.18 | -0.76% | 363.46 | 367.77 |
| 4 | 4 | 479.36 | 476.21 | -0.66% | 363.05 | 368.25 |

All 9 gated cells pass. Worst cycle error 2.33%, VMEM-wait error 1.41%. The 8-wave diagnostic 1-load cell is -3.20%. Its 2/4-load cells are within 1.81%.

`wmma_dualwave_scheduler` passes all 54 cells under the same default model with the updated gate (`dSQ_BUSY_CYCLES` primary, `dSQ_WAVE_CYCLES <= 3.5%` single-wave / `<= 5.0%` multi-wave, 54-cell MAPE within 2.0%/2.5%). The `ratio-k8-vop2-512` wave slope is 4.55% and passes the multi-wave 5.0% limit. Its busy slope is within 3.5%.

### Ring / L0V Status

Hardware proves the two 32 KiB per-CU split: `ring=16` (8 KiB) and `ring=64` (32 KiB) at `0x01` run at `145.0`/`145.7` cycles/load. `0x05` (opposite CUs) at `145.8` for `2 x 32 KiB`, while `0x03` (same CU, `64 KiB`) spills to `207.0`.

The model still misses that boundary: ring=16 is `180.6` cycles/load (VMEM wait `81.4`) and ring=64 is `248.5` (`149.2`). `0x05` and `0x03` are both about `230`. The writethrough cache model does not retain the full 32 KiB at ring=64 under this access order, and its hit path is slower than the hardware L0V path. This is the remaining load-use blocker before Study 1 can be gated.

### Remaining Limits

- Ring=64 L0V residency and the `0x03` same-CU spill are not reproduced. Study 1 and the L0V filler-hiding curve (Study 2) are not gated yet.
- Eight-wave high-depth bursts still overpredict because the post-L2 MALL/DRAM bandwidth path is absent. N<=4 is close, N=16 is `72.4` vs `40.8` cycles/load.
- The asymmetric Wave-X/Wave-Y return-queue scope is not implemented.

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
