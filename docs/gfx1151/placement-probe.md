# Wave Placement Microkernel Plan

## Purpose

This microkernel extends the load/WMMA workload with snapshots of gfx1151 hardware-placement registers. It is used to distinguish active-wave-count effects from the exact placement of waves on SIMD units and WGPs.

It records, for each wave and launch:
- launch index
- block index
- wave index within the workgroup
- load or WMMA role
- `HW_ID1` and `HW_ID2` at entry, midpoint, and exit

The snapshots can be decoded into wave, SIMD, WGP, shader-array, shader-engine, and workgroup identifiers.

## Attention-driven extension

The attention target makes occupancy and LDS-half placement a primary knob. Extend the placement matrix to 4 and 8 waves per SIMD and compare CU versus WGP mode, since LDS fragment reuse and staging depend on which SIMD pair and which 32-bank LDS half a wave lands in.

## Location

- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/placement_probe/hip/placement_probe.hip.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/placement_probe/main.go`
- Build script: `amd/tests/deterministic/gfx1151/placement_probe/hip/build.sh`

## Parameters

The computational workload uses the same controls as the load/WMMA probe:
- `mode`: `overlap`, `wmma-only`, or `load-only`
- `repeat-groups`
- `loads-per-group`
- `load-wave-count`
- `load-wave-mask`
- `grid-x`
- `launches`: repeated launches recorded in one snapshot buffer

## Current Progress

- Hardware verifies computational output, snapshot metadata, wave roles, and entry/mid/exit placement stability.
- Functional simulator verifies the same computational and metadata properties.
- Added missing `v_sub_co_u32` decoding and functional execution required by the generated kernel.
- Final functional matrix passed on both hardware and the emulator:
  - overlap, WMMA-only, and load-only
  - count-based selections `1` and `8`
  - masks `0x00`, `0xaa`, `0x55`, and `0x81` in representative modes
  - two workgroups and two launches per case
  - 9 hardware cases and 9 emulator cases

## Functional Limitation

The functional emulator does not currently model physical `HW_ID1` or `HW_ID2` values. `s_getreg_b32` returns zero for these sources. Therefore:
- hardware runs validate real, non-zero placement patterns
- functional runs validate output, metadata, roles, and stable register values
- physical placement IDs are not compared between hardware and functional emulation

A future timing or architectural-register model should provide meaningful simulated placement identifiers. The functional arithmetic path should not fabricate hardware IDs merely to satisfy the probe.

## Correctness Test

Build the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build.sh
```

Run a small hardware placement check:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe \
  --repeat-groups 2 --loads-per-group 2 \
  --grid-x 2 --launches 2 \
  --mode overlap --load-wave-mask 0xaa
```

Run the matching functional-emulator check:

```bash
go run ./amd/tests/deterministic/gfx1151/placement_probe \
  -disable-rtm -arch rdna35 -verify \
  -repeat-groups 2 -loads-per-group 2 \
  -grid-x 2 -launches 2 \
  -mode overlap -load-wave-mask 0xaa
```

At minimum, placement-related changes should rerun all three modes plus count-based and sparse-mask cases.

## Timing Questions

When precise timing work resumes, use this probe to determine:
- How workgroup waves map to the four SIMD32 units in a WGP.
- Whether load and WMMA roles alter placement or only scheduling after placement.
- Whether the same logical wave position maps consistently across launches.
- Whether the `>4` active-load-wave transition correlates with same-SIMD pairing or only WGP-wide population.
- Whether simulator allocation order reproduces the hardware placement patterns that matter for performance.

## Next Steps

- Add meaningful simulated placement-register values tied to dispatcher allocation.
- Compare repeated-launch placement distributions under low and high grid occupancy.
- Correlate placement snapshots with load/WMMA runtime regimes.
- Validate architecture-aware SIMD allocation order against hardware observations.
