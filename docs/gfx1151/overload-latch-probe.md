# Overload-Latch Microkernel Plan

## Purpose

This microkernel changes the set of active load waves between two phases of one kernel. It tests whether a high-pressure phase leaves persistent scheduler, VMEM, or wave-lifetime effects that alter the following phase.

It isolates:

- transitions between different active-load-wave sets
- whether overload behavior is tied only to current active waves or is latched
- wave retirement and resource release between phases
- scheduler and VMEM backpressure that outlives the instructions that created it
- sensitivity to the identity of load waves, not only the population count

## Location

- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/overload_latch_probe/hip/overload_latch_probe.hip.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/overload_latch_probe/main.go`
- Build script: `amd/tests/deterministic/gfx1151/overload_latch_probe/hip/build.sh`

## Parameters

- `phase0-groups`: repeated load groups in the first phase
- `phase1-groups`: repeated load groups in the second phase
- `loads-per-group`: vector loads per active wave and group
- `phase0-mask`: active load waves in phase 0
- `phase1-mask`: active load waves in phase 1

Each phase uses compact wave ranks so arbitrary masks consume disjoint input regions. The output is the sum of both phases for each lane's wave.

## Current Progress

- [x] Hardware and functional simulator harnesses verify deterministic per-lane output.
- [x] RDNA 3.5 `s_mov_b64` decoding required by the generated kernel is implemented.
- [x] Scratch scanning and full functional execution complete successfully.
- [x] Final mask-transition matrix passed on both hardware and the emulator:
  - `0x55 -> 0x55`
  - `0x55 -> 0xaa`
  - `0xaa -> 0x55`
  - `0x0f -> 0xf0`
  - `0xf0 -> 0x0f`
  - `0x01 -> 0xfe`
  - `0xfe -> 0x01`
  - 7 hardware cases and 7 emulator cases

## Correctness Test

Build the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/overload_latch_probe/hip/build.sh
```

Run a small hardware transition check:

```bash
./amd/tests/deterministic/gfx1151/overload_latch_probe/hip/build/overload_latch_probe \
  --phase0-groups 2 --phase1-groups 2 --loads-per-group 2 \
  --phase0-mask 0x55 --phase1-mask 0xaa \
  --warmup 1 --iters 1
```

Run the matching functional-emulator check:

```bash
go run ./amd/tests/deterministic/gfx1151/overload_latch_probe \
  -disable-rtm -arch rdna35 -verify \
  -phase0-groups 2 -phase1-groups 2 -loads-per-group 2 \
  -phase0-mask 0x55 -phase1-mask 0xaa
```

Changes to wave retirement, VMEM completion, scheduling, or scalar control flow should rerun the seven mask transitions listed above.

## Timing Questions

When precise timing work resumes, use this probe to determine:

1. Whether the slow `>4`-load-wave regime ends immediately when active-wave count drops.
2. Whether outstanding VMEM operations or queue occupancy delay the second phase.
3. Whether scheduler eligibility or resource bookkeeping remains pessimistic after waves stop issuing loads.
4. Whether changing the identities of active waves changes the transition independently of count.
5. Which simulator state best predicts any observed carry-over: VMEM queues, scoreboards, scheduler population, or front-end state.

## Next Steps

- [ ] Collect phase-separated hardware timing instead of only total-kernel timing.
- [ ] Add simulator diagnostics at the phase boundary.
- [ ] Compare low-to-high, high-to-low, and equal-population mask permutations.
- [ ] Use the result to decide whether the load-wave threshold requires an explicit latch or emerges from existing queue lifetime.
