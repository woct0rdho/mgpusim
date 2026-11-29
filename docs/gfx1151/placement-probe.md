# Wave Placement Microkernel Plan

## Purpose

This microkernel extends the load/WMMA workload with snapshots of gfx1151 hardware-placement registers. It distinguishes active-wave-count effects from the exact placement of waves on SIMD units and WGPs.

It records, for each wave and launch:
- launch index
- block index
- wave index within the workgroup
- load or WMMA role
- `HW_ID1` and `HW_ID2` at entry, midpoint, and exit

`HW_ID1` carries the wave slot, SIMD, WGP, shader-array, and shader-engine identifiers. `HW_ID2` reports queue and pipeline identity, not workgroup identity. The snapshot's block and wave indices identify the workgroup position. The decoded placement is therefore stable and comparable across launches even when `HW_ID2` is not interpreted.

## Occupancy and execution-mode matrix

The attention target makes occupancy and LDS-half placement a primary knob. The probe now sweeps workgroup sizes that produce 2, 4, 8, and 16 waves per active SIMD, and it builds both WGP-mode and CU-mode kernels. The `--wg-x` control selects the workgroup size. A workgroup of 256, 512, or 1024 threads contains 8, 16, or 32 waves.

## Location

- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/placement_probe/hip/placement_probe.hip.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/placement_probe/main.go`
- Build script: `amd/tests/deterministic/gfx1151/placement_probe/hip/build.sh`

The build script produces two hardware binaries. `placement_probe` uses the compiler default WGP mode (`workgroup_processor_mode=1`). `placement_probe_cu` uses `-mcumode` (`workgroup_processor_mode=0`).

## Parameters

The computational workload uses the same controls as the load/WMMA probe:
- `mode`: `overlap`, `wmma-only`, or `load-only`
- `repeat-groups`
- `loads-per-group`
- `load-wave-count`
- `load-wave-mask`
- `grid-x`
- `wg-x`: workgroup size in threads, from 32 to 1024 in multiples of 32
- `launches`: repeated launches recorded in one snapshot buffer
- `summary-only`: suppress per-wave rows and print only occupancy, drift, and aggregate summaries

## Current Progress

- Hardware and the functional emulator verify computational output, snapshot metadata, wave roles, and entry/mid/exit placement stability.
- The hardware matrix covers workgroup sizes 256, 512, and 1024 in both WGP and CU mode, with count-based and sparse-mask load waves.
- The functional matrix covers overlap, WMMA-only, and load-only. Count-based selections. Masks `0x00`, `0x55`, `0x81`, `0xaa`, and their 16- and 32-wave equivalents. One and two workgroups, and repeated launches.
- The probe now reports a compact occupancy summary, placement drift against launch 0, and per-launch kernel time from HIP events.
- The functional emulator and timing dispatcher now provide simulated `HW_ID1` values. The functional model derives them from the workgroup and wave index through the architecture allocation order. The timing model derives them from the actual dispatcher SIMD allocation and per-CU WGP, shader-array, and shader-engine topology. `HW_ID2` remains zero because no queue/pipeline model exists.

## Measured placement rules

The gfx1151 allocation order is `0, 2, 1, 3`: wave 0 goes to SIMD 0, wave 1 to SIMD 2, wave 2 to SIMD 1, and wave 3 to SIMD 3. Each subsequent group of four waves returns to SIMD 0 with the next wave slot.

A single workgroup fills the WGP according to the execution mode:

| Mode | Workgroup threads | Waves | Placement |
|---|---:|---:|---|
| WGP | 256 | 8 | four SIMDs, 2 waves each |
| WGP | 512 | 16 | four SIMDs, 4 waves each |
| WGP | 1024 | 32 | four SIMDs, 8 waves each |
| CU | 256 | 8 | SIMD 0 and 2, 4 waves each |
| CU | 512 | 16 | SIMD 0 and 2, 8 waves each |
| CU | 1024 | 32 | SIMD 0 and 2, 16 waves each |

CU mode packs one workgroup into one CU half, so only the SIMD 0/2 partition is visible. When a second workgroup is resident on the same WGP, it uses the other half, SIMD 1/3, and the aggregate WGP occupancy reaches all four SIMDs. This is why CU mode and WGP mode can show the same aggregate occupancy at high grid sizes but different placement for a single workgroup.

## Repeated launches and occupancy

At low occupancy, placement is not pinned across launches:
- Two 256-thread workgroups produce 16 waves over two WGPs. Every wave moved between launches (`moved=16/16` per launch) as the WGP index advanced.
- One 512- or 1024-thread workgroup keeps its WGP but alternates shader engine between launches.

At high occupancy, placement is stable:
- 40 workgroups of 256 threads produce 320 waves over all 20 WGPs, 16 waves per WGP and 4 waves per SIMD. No wave moved across four launches (`moved=0/320`).
- The same high-occupancy distribution holds in CU mode once both CU halves of each WGP are populated.

This means a timing model that pins a logical wave position to a fixed WGP across launches will match high-occupancy kernels but not low-occupancy launches. The functional model currently uses the pinned mapping. The timing dispatcher can rotate because it assigns from the actual resource pool.

## Placement and runtime

Warm kernel times from four launches, discarding the first launch, with 512 repeat groups and one load per load wave. Relative values are more useful than absolute values because the APU clock is not locked.

| Mode | Grid | WG threads | Waves | Max waves/SIMD | Warm time (ms) |
|---|---:|---:|---:|---:|---:|
| WGP | 1 | 256 | 8 | 2 | 0.1245 |
| WGP | 1 | 512 | 16 | 4 | 0.1662 |
| WGP | 1 | 1024 | 32 | 8 | 0.2447 |
| CU | 1 | 256 | 8 | 4 | 0.1670 |
| CU | 1 | 512 | 16 | 8 | 0.2824 |
| CU | 1 | 1024 | 32 | 16 | 0.4200 |
| WGP | 2 | 256 | 16 | 2 | 0.1249 |
| WGP | 4 | 256 | 32 | 2 | 0.1260 |
| WGP | 40 | 256 | 320 | 4 | 0.2419 |

The overlap runtime tracks waves per active SIMD more closely than total waves. Sixteen waves spread over two WGPs at 2 waves/SIMD cost about the same as eight waves on one WGP. Sixteen waves packed into four SIMDs at 4 waves/SIMD cost more, and CU mode at 8 waves/SIMD costs more again.

WMMA-only shows the same direction more cleanly: 8 waves at 2/SIMD take about 0.20 ms whether they occupy one or two WGPs, while 16 waves at 4/SIMD on one WGP take about 0.39 ms and 16 waves at 8/SIMD in CU mode take about 0.76 ms. Load-only does not follow this rule as closely because VMEM throughput and the shared completion path dominate. Use the load/WMMA probe for that regime.

## Functional limitation

The simulated IDs are deterministic model values, not physical hardware placement IDs. In particular:
- The functional model assigns the workgroup's block index to a fixed virtual WGP/shader-array/shader-engine mapping and does not rotate placements across launches.
- The timing model fills `HW_ID1` from the dispatcher allocation and the per-CU topology, so its SIMD and wave-slot fields follow the modeled resource pool.
- `HW_ID2` reports queue/pipeline identity. No queue model exists, so it stays zero.
- Functional runs validate output, metadata, roles, and ID stability, not equality with hardware IDs.
- Full timing-mode runs of this kernel currently stop in the existing gfx1151 CU model with a VGPR slice-bounds failure: the timing launch path presents 64-lane waves to the 32-lane CU, so lane 32 writes past the VGPR allocation. The placement-ID path is unit-tested, but end-to-end timing validation waits for that wave-size fix.

## Correctness Test

Build both hardware probes:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build.sh
```

Run a small WGP-mode hardware placement check:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe \
  --repeat-groups 2 --loads-per-group 2 \
  --grid-x 2 --launches 2 \
  --mode overlap --load-wave-mask 0xaa
```

Run the CU-mode variant and a 4-waves-per-SIMD case:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe_cu \
  --wg-x 256 --repeat-groups 2 --loads-per-group 1 \
  --grid-x 1 --launches 2 --mode overlap --load-wave-mask 0xaa

./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe \
  --wg-x 512 --repeat-groups 2 --loads-per-group 1 \
  --grid-x 1 --launches 2 --mode overlap --load-wave-mask 0xaaaa
```

Run the matching functional-emulator check and print the simulated placement:

```bash
go run ./amd/tests/deterministic/gfx1151/placement_probe \
  -disable-rtm -arch rdna35 -verify -dump-placement \
  -repeat-groups 2 -loads-per-group 2 \
  -grid-x 2 -launches 2 \
  -mode overlap -load-wave-mask 0xaa -wg-x 256
```

Use `--summary-only` or `-dump-placement` for occupancy and drift comparisons without thousands of per-wave rows. At minimum, placement-related changes should rerun all three modes, count-based and sparse-mask cases, and the 256/512/1024-thread matrix in both execution modes.

## Timing Questions

The measured placement answers the original questions:
- Workgroup waves map to SIMDs in the order `0, 2, 1, 3` in WGP mode. CU mode uses the SIMD 0/2 half of that order for one workgroup.
- Load and WMMA roles do not change placement. They share the same SIMD and wave-slot mapping.
- Low-occupancy launches rotate placement. High-occupancy launches are stable.
- The synthetic `>4` active-load-wave threshold is not explained by same-SIMD pairing alone. Placement changes with waves per SIMD, but the load-only transition remains a separate VMEM mechanism.

## Next Steps

- Use the completed 256/512/1024 and CU/WGP matrix as the placement regression for every dispatcher or allocation change.
- Add queue/pipeline identity to the model before interpreting `HW_ID2`.
- Re-run the placement runtime table after the gfx1151 timing CU VGPR allocation failure is fixed, with clock telemetry recorded.
- Add an attention-shaped fragment case once the LDS-fed WMMA probe exists, so placement, LDS-half selection, and fragment bandwidth are measured together.
