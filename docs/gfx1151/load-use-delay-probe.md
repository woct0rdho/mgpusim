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

This pass closes single-WGP `global_load_b128` request/completion timing: `SEG=GLOBAL` vs `SEG=FLAT` counter rules, one logical WGP with four SIMD units, 1-wave load-use VALU hiding and `s_waitcnt_depctr va_vdst(0)`, burst depth (`N = 1..16`) and partial `vmcnt(K)` waits at `1..8` waves, and the corrected 1/2/4-wave slope gate. Cache-tier resident latencies and asymmetric queue-scope studies remain explicitly limited below. WGP front-end/priority/prefetch scaling, LDS banking/fragments, VMEM+LDS+WMMA overlap, and multi-WGP bandwidth live in their own microkernels (see `plan.md`).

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

The burst kernel issues `N` loads back-to-back before one `vmcnt(0)` wait. The checksum consumes every loaded vector, so no load is dead-code eliminated. The compiler is prevented from reading loaded values before the wait with an opaque zero token, and the HSACO is checked to have all `N` loads before the measured `s_waitcnt`.

One active wave, `repeat=256`:

| Burst loads | HW cycles/load | HW `vmcnt` wait/load | Model cycles/load |
|---:|---:|---:|---:|
| 1 | 452.6 | 366.6 | 461.5 |
| 2 | 237.7 | 187.7 | 241.6 |
| 4 | 126.7 | 95.4 | 128.9 |
| 8 | 70.5 | 48.9 | 73.2 |
| 16 | 42.3 | 25.5 | 46.5 |

Partial waits (`vmcnt(K)`) leave K requests outstanding. One active wave:

| Burst loads | Keep | HW cycles/load | HW `vmcnt` wait/load | Model cycles/load | Model `vmem` wait/load |
|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 70.5 | 48.9 | 73.2 | 51.9 |
| 8 | 2 | 70.2 | 47.9 | 72.3 | 51.9 |
| 8 | 4 | 70.2 | 46.9 | 72.3 | 51.9 |
| 8 | 6 | 70.2 | 45.4 | 72.3 | 51.9 |
| 16 | 0 | 42.3 | 25.5 | 46.5 | 30.4 |
| 16 | 4 | 42.1 | 24.5 | 46.0 | 30.4 |
| 16 | 8 | 42.1 | 23.5 | 46.0 | 30.4 |
| 16 | 12 | 42.1 | 22.5 | 46.0 | 30.4 |

The partial wait changes hardware wait by only about one cycle per kept request, and total cycles stay flat: the tail requests complete almost together. Neither shape shows a hard per-wave in-flight knee through 16 outstanding loads.

### Consumer Isolation

`--burst-consume` uses separate compile-time kernels (`N=16`) so the checksum baseline is not disturbed. One wave and eight waves:

| Consumer | 1 wave HW | 8 waves HW | Model 1 wave | Model 8 waves |
|---|---:|---:|---:|---:|
| no consumer VALU | 29.7 | 30.0 | 37.2 | 56.0 |
| checksum | 42.3 | 42.9 | 46.5 | 59.3 |
| four independent accumulators | 40.1 | 40.6 | 46.0 | 60.9 |

Hardware is nearly flat across waves. The checksum adds about 12.6 cycles/load and the independent accumulators about 10.5. The model overpredicts both the base load path and the consumer tail. The burst table uses the compile-time checksum kernel.

### Determinism

- Instruction and wave counts are fixed by the code and masks.
- Repeated fixed-clock runs of the 8-wave, 4-load case gave `598,766` and `598,935` cycles per wave (0.03% spread).
- The probe's five-launch average is stable well below the 2.5% gate. Cold/warm cache state must still be held fixed per cell.
- The 20-bit shader-cycle counter wraps on long runs. The probe now takes a modular delta per repeat group and sums those deltas, so `repeat=1024` with 2/4 loads no longer aliases.

## Review Outcomes and Results

The review found six real issues. The following fixes are in the branch:
- Removed the duplicate `global_load_b128` from the dependent and independent consumer macros. Disassembly of `load_use_delay_probe_dependent_p0_q0_kernel` now shows exactly one `global_load_b128` per logical load.
- Replaced the 1,589-instruction runtime filler `switch` with compile-time kernel symbols for every supported `(dependent|independent, pre, post)` combination. The measured loop is now compact and the switch-tree fetch stall is gone.
- Bound `checksum` into an `asm volatile` barrier immediately before the end `clock64()`/`s_getreg_b32`, preventing the end timer from being hoisted above the consumer.
- Restricted `LGKMCNT` accounting to generic FLAT (`Segment == 0`). `global_load_*`/`global_store_*` (`Segment == 2`) no longer increment `OutstandingScalarMemAccess`.
- Made `s_clause` arbitration per-SIMD instead of WGP-wide, and corrected `waveBlockedByOtherClause` to the same-SIMD locked execution unit.
- Reverted `ScalarUnitCount` to 1 for gfx1151. The two-scalar-unit experiment shifted WMMA phase alignment and was not needed for the corrected clause behavior.
- Added the `-gfx1151-inst-block-fetch` platform option. The load-use model uses RDNA 3.5 block fetch with three-line L0I prefetch. WMMA keeps its calibrated no-block-fetch configuration by default.
- Recalibrated `VMemResultLatency` to 192 cycles for the corrected single-load stream. The model now reaches the measured 366-cycle MALL-hit wait.

### Final 9-cell gate

Hardware is fixed at 1500 MHz, 200 warmup launches, five timed launches. The model runs with `-gfx1151-inst-block-fetch`.

| Active waves | Loads/group | HW cycles/load | Model | Error | Model wait/load | HW wait/load |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 533.81 | 532.38 | -0.27% | 366.84 | 367.04 |
| 1 | 2 | 495.52 | 499.40 | +0.78% | 366.84 | 367.04 |
| 1 | 4 | 476.97 | 483.35 | +1.34% | 364.42 | 366.75 |
| 2 | 1 | 533.85 | 533.56 | -0.06% | 365.12 | 367.07 |
| 2 | 2 | 495.47 | 500.43 | +1.00% | 365.12 | 367.07 |
| 2 | 4 | 476.97 | 483.92 | +1.46% | 364.28 | 366.64 |
| 4 | 1 | 534.80 | 534.97 | +0.03% | 364.34 | 367.77 |
| 4 | 2 | 495.96 | 500.91 | +1.00% | 364.34 | 367.77 |
| 4 | 4 | 479.36 | 483.92 | +0.95% | 364.23 | 368.25 |

Worst gated slope error is 1.46%. Diagnostic 8-wave cells are -1.28%/-0.17%/+0.33% for 1/2/4 loads.

### Regression checks

- `python3 ~/tmp/mgpusim/wmma-dualwave-validation/compare_pmc.py`: all 54 WMMA cells pass after reverting `ScalarUnitCount` and keeping block fetch off by default.
- `go test -count=1 ./...`: passes.
- `golangci-lint run ./... --timeout=10m`: 0 issues.
- Disassembly: one `global_load_b128` per load in the latency kernels. Burst end timer follows the consumer barrier.
- `placement_probe` functional/placement baseline is unchanged.

### Remaining limits

- In-dispatch L0V/GL1/GL2/MALL latency tiers and the asymmetric Wave-X/Wave-Y queue-scope experiment are not part of this pass. The 366-cycle result is the warm-MALL stream. `VMemResultLatency = 192` is a MALL-stream tail, not a per-level cache latency.
- The two hardware CU halves still share one logical VMEM transaction pipeline in the model. Block fetch is a platform option, not yet the unconditional gfx1151 configuration.
- The cache-tier and queue-scope studies are deferred to the probes proposed in `plan.md`.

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
