# Load and WMMA Dual-Wave Scheduler Microkernel Plan

## Purpose

This microkernel mixes load waves and WMMA waves in the same workgroup. It is the main focused target for studying scheduler-driven VMEM/compute overlap on gfx1151, where there is no `cp.async`-style software-managed copy path.

It isolates:
- `global_load_b128` execution and completion
- overlap between VMEM waves and WMMA waves
- the effect of the number and identity of active load waves
- wave lifetime and scheduler backpressure
- workgroup and WGP residency effects
- `s_waitcnt`, clauses, instruction prefetch directives, and priority behavior emitted around the loop

## Attention-driven extension

The attention target makes this probe the bridge to the matmul and attention milestones. Extend it with LDS-fed WMMA fragments (16x16 fragments with lanes 16-31 duplicating lanes 0-15), 1/2/3 WMMAs per fragment, the per-CU VMEM issue port, four-load-wave staging, barrier/de-phasing variants, priority and clause policies, and `s_sleep`/`s_wakeup` producer-consumer synchronization. The current global-load/WMMA mix remains the baseline. The attention-shaped staging loop is the gate for the LDS-fed ceiling.

## Location

- Kernel: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/kernel.hip.cpp`
- Hardware harness: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/benchmark.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/main.go`
- Build script: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh`

## Parameters

- `mode`:
  - `overlap`: selected waves load. Remaining waves execute WMMA
  - `wmma-only`: all unselected waves execute WMMA
  - `load-only`: selected waves load. Other waves write zero
- `repeat-groups`: repeated work per wave
- `loads-per-group`: vector loads issued by each active load wave per group
- `load-wave-count`: number of leading load waves
- `load-wave-mask`: explicit low-eight-bit load-wave selection
- `grid-x`: number of workgroups

Explicit masks also encode each load wave's compact input rank so arbitrary wave selections read disjoint input regions.

## Current Progress

- Hardware and simulator harnesses verify deterministic output for load and WMMA roles.
- `s_set_inst_prefetch_distance` is decoded and treated as a functional no-op rather than a conditional branch.
- Wave32 multi-wave execution is correct in the functional launch path.
- Functional checks cover overlap, WMMA-only, load-only, count-based selection, and sparse masks.
- Final functional matrix passed on both hardware and the emulator:
  - all three modes
  - load-wave counts `0`, `1`, `7`, and `8`
  - masks `0x00`, `0x55`, `0xaa`, `0x81`, and `0x7e` in representative modes
  - 12 hardware cases and 12 emulator cases

Hardware profiling has also identified a workload regime where increasing active load waves beyond four extends wave lifetime disproportionately to the increase in instruction and memory traffic. Keep the detailed counter and ATT caveats in the profiler note rather than treating every profiler field as ground truth.

## Correctness Test

Build the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh
```

Run a small hardware overlap check:

```bash
./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build/benchmark_load_wmma_dualwave_scheduler \
  --repeat-groups 2 --loads-per-group 2 --grid-x 2 \
  --mode overlap --load-wave-mask 0x55 \
  --warmup 1 --iters 1
```

Run the matching functional-emulator check:

```bash
go run ./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 -verify \
  -repeat-groups 2 -loads-per-group 2 -grid-x 2 \
  -mode overlap -load-wave-mask 0x55
```

At minimum, changes to scheduling, VMEM, WMMA, launch handling, or wait instructions should rerun:
- `overlap`, `wmma-only`, and `load-only`
- `load-wave-count` values `0`, `1`, `7`, and `8`
- sparse masks such as `0x55` and `0xaa`

## Timing Questions

When precise timing work resumes, this probe should answer:
- How many load waves can overlap WMMA effectively within one WGP?
- What mechanism creates the observed transition once active load waves exceed four?
- Is the transition caused by VMEM completion, scoreboard pressure, scheduler eligibility, front-end pressure, or a shared WGP resource?
- Does the exact SIMD pairing of load and WMMA waves matter after active-wave count is controlled?
- How do `s_waitcnt`, `s_clause`, `s_delay_alu`, `s_setprio`, and instruction prefetch distance alter overlap?
- Can the model reproduce wave-lifetime and blocked-reason trends without inventing extra memory traffic?

## Next Steps

- Reproduce the active-load-wave threshold with simulator diagnostics.
- Separate count effects from exact placement effects using the placement probe.
- Compare load-only and overlap cases to isolate WMMA peer interference.
- Calibrate grouped VMEM penalties and result-ready latency against focused cases.
- Carry the resulting overlap model into representative FP16 matmul tiles.
