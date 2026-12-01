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

This microkernel owns single-WGP `global_load_b128` request, return, and load-use dependency timing: `SEG=GLOBAL` vs `SEG=FLAT` counter rules, the unified 128 B block-fetch/L0I demand path, 1-wave `dependent` and `independent` load-use VALU hiding (`pre-use-filler-ops = 0..64`) and `s_waitcnt_depctr va_vdst(0)`, burst depth (`N = 1..16`) and partial `vmcnt(K)` waits across `1..8` waves (`0x01, 0x03, 0x05, 0x0f, 0xff`), in-dispatch ring reuse, and the 9-cell slope gate.

The single `-gpu gfx1151` model now uses the same fetch, branch, and VMEM parameters for this probe and `wmma_dualwave_scheduler`. There is no per-benchmark flag. Off-WGP GL1/GL2/MALL/DRAM bandwidth, per-level cache hit latencies, per-CU VMEM port splitting, and Wave-X/Wave-Y queue-scope isolation remain in `cache-hierarchy-bw-probe.md` and the deferred load-use studies. WGP front-end/priority/prefetch scaling, LDS banking/fragments, and VMEM+LDS+WMMA overlap live in their own microkernels (see `plan.md`).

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
- `ring-loads`: `0`, `16`, `32`, `64`, or `128` vectors per wave. Nonzero wraps repeat-group addresses within one dispatch so L0V/L1V state survives across groups. It requires `burst-loads=1`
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

The final one-wave and eight-wave burst tables, including the compiler-wait fix, are in Burst and Consumer Results below. The old table used the pre-fix code and is superseded.

### Determinism

- Instruction and wave counts are fixed by the code and masks.
- Repeated fixed-clock runs of the 8-wave, 4-load case gave `598,766` and `598,935` cycles per wave (0.03% spread).
- The probe's five-launch average is stable well below the 2.5% gate. Cold/warm cache state must still be held fixed per cell.
- The 20-bit shader-cycle counter wraps on long runs. The probe now takes a modular delta per repeat group and sums those deltas, so `repeat=1024` with 2/4 loads no longer aliases.

## Unified Timing Model Results

The review identified a real default-model split: the load-use probe needed block fetch while WMMA was calibrated without it, so a per-benchmark flag was the only way both passed. That split is removed. The gfx1151 model now uses one 128 B, three-block demand-fetch window for every kernel, and the CLI flag and its builder plumbing are gone.

Results under that single default configuration:
- `load-use-delay-probe`: all 9 gated slope cells pass. Worst cycle-slope error 1.02%, VMEM-wait error 1.23%. The 8-wave diagnostic cells pass as well.
- `wmma_dualwave_scheduler`: all 54 gated cells pass, including `ratio-k8-vop2-512` and `ratio-k16-vopd-512`. Fetch-wait and deterministic instruction/wave deltas pass.
- `go test -count=1 ./...` passes and `golangci-lint run ./... --timeout=10m` reports 0 issues.
- Disassembly of the burst kernels shows one `global_load_b128` per logical load and no compiler-inserted `vmcnt(15)..vmcnt(1)` waits. The final drain is an explicit `vmcnt(0)` bound to every loaded vector.

### Final 9-cell gate

Hardware is fixed at 1500 MHz, 200 warmup launches, five timed launches. The model is the default `-gpu gfx1151` configuration.

| Active waves | Loads/group | HW cycles/load | Model | Error | Model wait/load | HW wait/load |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 533.81 | 528.38 | -1.02% | 366.88 | 367.04 |
| 1 | 2 | 495.52 | 496.40 | +0.18% | 366.88 | 367.04 |
| 1 | 4 | 476.97 | 480.85 | +0.81% | 364.43 | 366.75 |
| 2 | 1 | 533.85 | 529.79 | -0.76% | 365.00 | 367.07 |
| 2 | 2 | 495.47 | 497.51 | +0.41% | 365.00 | 367.07 |
| 2 | 4 | 476.97 | 481.42 | +0.93% | 364.15 | 366.64 |
| 4 | 1 | 534.80 | 530.99 | -0.71% | 364.94 | 367.77 |
| 4 | 2 | 495.96 | 497.81 | +0.37% | 364.94 | 367.77 |
| 4 | 4 | 479.36 | 481.39 | +0.42% | 364.16 | 368.25 |

Worst gated slope error is 1.02%. Diagnostic 8-wave cells are -2.09%/-0.74%/-0.15% for 1/2/4 loads. VMEM-wait errors stay within 1.23%.

### Burst and Consumer Results

One active wave, `repeat=256`:

| Burst loads | HW cycles/load | Model cycles/load | HW `vmcnt` wait/load | Model `vmem` wait/load |
|---:|---:|---:|---:|---:|
| 1 | 418.1 | 456.0 | 367.1 | 369.0 |
| 2 | 223.0 | 236.4 | 188.0 | 185.3 |
| 4 | 118.9 | 126.3 | 95.4 | 92.3 |
| 8 | 66.6 | 71.3 | 48.9 | 45.8 |
| 16 | 40.4 | 45.8 | 25.5 | 23.8 |

Eight active waves, per active load wave:

| Burst loads | HW cycles/load | Model cycles/load | HW `vmcnt` wait/load | Model `vmem` wait/load |
|---:|---:|---:|---:|---:|
| 1 | 420.0 | 436.2 | 368.6 | 363.8 |
| 2 | 224.7 | 226.8 | 189.4 | 183.4 |
| 4 | 120.2 | 126.8 | 96.6 | 96.3 |
| 8 | 67.4 | 84.1 | 49.6 | 60.3 |
| 16 | 40.8 | 60.6 | 25.8 | 39.5 |

Consumer isolation at `N=16`:

| Consumer | 1 wave HW | 1 wave model | 8 waves HW | 8 waves model |
|---|---:|---:|---:|---:|
| no consumer VALU | 29.6 | 36.2 | 29.9 | 56.9 |
| checksum | 40.4 | 45.8 | 40.9 | 60.6 |
| four independent accumulators | 40.5 | 45.8 | 41.1 | 60.6 |

### Remaining Limits

The model has no per-level L0V/GL1/GL2/MALL hit model and no explicit two-per-CU VMEM ports. The 192-cycle `VMemResultLatency` represents the warm-MALL tail for a miss, so it is charged to high-depth bursts as well. As a result, 8-wave `N=8/16` bursts and the consumer-isolation cells above overpredict. N<=4 and the one-wave sweep remain within about 13%. Cache-tier resident latency/bandwidth and Wave-X/Wave-Y queue-scope isolation are therefore still tracked by `cache-hierarchy-bw-probe.md`, not claimed as calibrated here.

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
