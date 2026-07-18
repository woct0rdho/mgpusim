# Load-Use Delay Microkernel Plan

## Purpose

This microkernel measures the delay between `global_load_b128` and its consumers. It separates dependency latency from unrelated VALU work by providing dependent and independent first-consumer variants.

It isolates:

- VMEM result-ready latency
- register-scoreboard behavior
- explicit `s_waitcnt vmcnt(0)` and dependency-counter waits
- independent work that can hide load latency
- interference from peer VALU waves
- the distinction between load completion and first dependent use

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
- `loads-per-group`: load sequences per group
- `pre-use-filler-ops`: supported values `0`, `4`, `8`, `12`, `16`, `24`, `32`, `48`, `64`
- `post-use-filler-ops`: supported values `0`, `64`

The kernel records cycle-related fields, checksums, and arithmetic sinks for each wave.

## Current Progress

- [x] Hardware verifies non-zero cycle samples for active load waves.
- [x] Hardware and the functional emulator verify load-wave checksums.
- [x] Hardware and the functional emulator verify arithmetic sinks for load, VALU-peer, and idle waves.
- [x] The stronger sink check exposed and fixed an RDNA 3.5 VOP2 opcode collision where `v_xor_b32` was decoded as legacy `v_subb_u32`.
- [x] Dynamic filler selection exposed and fixed 64-bit scalar operand widths and wave32 comparison-destination widths.
- [x] Final functional matrix passed on both hardware and the emulator:
  - dependent and independent consumer modes
  - all 9 supported pre-use filler counts
  - both supported post-use filler counts
  - `load-mask=0x55`, `valu-mask=0xaa`
  - 36 hardware cases and 36 emulator cases

## Functional Limitation

Functional `s_getreg_b32` currently returns zero for shader-cycle and related architectural timing registers. Functional correctness therefore requires exact checksums and sinks but does not require non-zero cycle fields.

The hardware harness still checks non-zero cycle samples. Precise cycle-counter modeling belongs to the future timing model or a specialized architectural-register implementation, not an arithmetic workaround in the functional kernel.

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

For the full correctness matrix, run both consumer modes across:

```text
pre-use-filler-ops:  0 4 8 12 16 24 32 48 64
post-use-filler-ops: 0 64
```

## Timing Questions

When precise timing work resumes, use the probe to determine:

1. Earliest dependent-use time after `global_load_b128`.
2. How much independent VALU work hides VMEM latency.
3. Whether `vmcnt` completion and register readiness become visible at different times.
4. How peer VALU waves affect load-wave progress.
5. Whether load-use delay depends on SIMD placement or WGP-wide pressure.
6. How the measured latency changes for cache-hit, cache-miss, and refill cases.

## Next Steps

- [ ] Model or expose architectural timing registers without changing functional arithmetic semantics.
- [ ] Re-run the filler sweep under controlled cache states.
- [ ] Compare dependent and independent curves against simulator scoreboard states.
- [ ] Calibrate VMEM result-ready and grouped-load penalties from the smallest cases first.
- [ ] Validate the resulting load-use model inside the load/WMMA and FP16 matmul workloads.
