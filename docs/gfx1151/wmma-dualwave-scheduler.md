# WMMA Dual-Wave Scheduler Microkernel Plan

## Purpose

This microkernel isolates wave32 WMMA execution without VMEM or LDS traffic. It is the smallest calibration target for:
- `v_wmma_f32_16x16x16_f16` functional semantics
- WMMA instruction latency and throughput
- issue behavior with one or more resident waves
- SIMD and WGP scheduler competition
- front-end pressure from a repeated WMMA instruction stream

The kernel executes eight WMMA instructions per repeat group and writes one accumulator value per lane.

## Attention-driven extension

The attention target shows that a fixed 32-cycle WMMA occupancy is not enough: the issue interval and the marginal cost of interleaved VALU both depend on the number of waves per SIMD. Extend this probe with 1, 2, 4, and 8 waves per SIMD, independent and dependent VALU streams, VOPD pairs, and `v_exp_f32`/`v_exp_f16` interleaved with the WMMA stream. The goal is a wave-count-dependent WMMA issue interval and VALU co-issue model, not another single latency number.

## Location

- Kernel: `amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/kernel.hip.cpp`
- Hardware harness: `amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/benchmark.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/main.go`
- Build script: `amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh`

## Parameters

- `repeat-groups`: controls the number of repeated eight-WMMA groups
- `wg-x`: selects the number of threads and therefore resident wave32 wavefronts per workgroup
- `grid-x`: selects the number of workgroups

The expected output is deterministic: each lane accumulates `repeat_groups * 8 * 16`.

## Current Progress

- Hardware harness verifies the output of every launched lane.
- Functional simulator harness verifies the same expected output.
- Wave32 dispatch is propagated correctly through the functional command processor.
- WMMA functional execution passes for workgroup sizes 32, 64, 128, and 256.
- Final functional matrix passed on both hardware and the emulator:
  - workgroup sizes: `32`, `64`, `128`, `256`
  - grid sizes: `1`, `2`
  - 8 hardware cases and 8 emulator cases

## Correctness Test

Build the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh
```

Run a small hardware check:

```bash
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 2 --wg-x 256 --grid-x 2 --warmup 1 --iters 1
```

Run the matching functional-emulator check:

```bash
go run ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 -verify \
  -repeat-groups 2 -wg-x 256 -grid-x 2
```

For a full correctness sweep, repeat both commands for `wg-x` values `32`, `64`, `128`, and `256`, and for `grid-x` values `1` and `2`.

## Timing Questions

When precise timing work resumes, use this probe to determine:
- Single-wave WMMA latency.
- Steady-state WMMA issue throughput.
- Whether multiple waves on one SIMD hide the full latency.
- Whether waves on peer SIMDs within the WGP contend for a shared WMMA resource.
- How `s_setprio`, fetch pressure, and surrounding VOPD instructions affect sustained issue.

The timing model should match more than average runtime. It should also reproduce the change in ready/running wave population and blocked reasons as workgroup size increases.

## Next Steps

- Re-establish hardware timing baselines with stable clock and workload settings.
- Separate latency and throughput experiments rather than fitting both from one repeated loop.
- Compare one-wave, same-SIMD multi-wave, and cross-SIMD residency cases.
- Use the calibrated WMMA path as an input to the FP16 matrix multiplication milestone.
