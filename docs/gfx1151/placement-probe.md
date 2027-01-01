# Wave Placement Microkernel Results

## Status

Completed. Hardware, functional-emulator, and timing-model placement behavior are verified for WGP and CU modes. This probe serves as the placement regression baseline.

## Purpose

This microkernel extends the load/WMMA workload with snapshots of gfx1151 hardware-placement registers. It distinguishes active-wave-count effects from the exact placement of waves on SIMD units and WGPs.

It records, for each wave and launch:
- launch index
- block index
- wave index within the workgroup
- load or WMMA role
- `HW_ID1` and `HW_ID2` at entry, midpoint, and exit

`HW_ID1` carries the wave slot, SIMD, WGP, shader-array, and shader-engine identifiers. `HW_ID2` reports queue and pipeline identity, not workgroup identity. The snapshot's block and wave indices identify the workgroup position.

## Occupancy and execution-mode matrix

The probe covers workgroup sizes producing 8, 16, and 32 waves per workgroup (256, 512, and 1024 threads) in both WGP mode and CU mode (`-mcumode` / `.workgroup_processor_mode = 0`). It covers count-based and sparse-mask load waves across `overlap`, `wmma-only`, and `load-only`, one and two workgroups, and repeated launches.

## Location and artifacts

- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/placement_probe/hip/placement_probe.hip.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/placement_probe/main.go`
- Build script: `amd/tests/deterministic/gfx1151/placement_probe/hip/build.sh`

The build produces `placement_probe` (compiler default WGP mode) and `placement_probe_cu` (`-mcumode`).

## Parameters

- `mode`: `overlap`, `wmma-only`, or `load-only`
- `repeat-groups`
- `loads-per-group`
- `load-wave-count`
- `load-wave-mask`
- `grid-x`
- `wg-x`: workgroup size in threads, from 32 to 1024 in multiples of 32
- `launches`: repeated launches recorded in one snapshot buffer
- `summary-only`: suppress per-wave rows and print occupancy, drift, and aggregate summaries

## Verification results

- Hardware and the functional emulator verify computational output, snapshot metadata, wave roles, and entry/mid/exit placement stability across the full WGP/CU workgroup-size matrix.
- The functional matrix covers `overlap`, `wmma-only`, and `load-only`, count-based selections, masks `0x00`, `0x55`, `0x81`, `0xaa` and their 16- and 32-wave equivalents, one and two workgroups, and repeated launches.
- Simulated `HW_ID1` values are produced by both the functional emulator and the timing dispatcher. The functional model derives them from the workgroup and wave index through the architecture allocation order. The timing model derives them from the dispatcher SIMD allocation and per-CU WGP/shader-array/shader-engine topology. `HW_ID2` remains zero because no queue/pipeline model exists.
- Timing mode passes the 32-, 256-, 512-, and 1024-thread cases. Supporting fixes preserve launch wavefront size through `GridBuilderState`, limit the wave32 VGPR reset to active lanes, ignore writes to the null register, and size the dispatcher latency table for 32-wave workgroups.
- The probe reports compact occupancy summaries, placement drift against launch 0, and per-launch HIP-event kernel time.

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

CU mode packs one workgroup into one CU half, so only the SIMD 0/2 partition is visible. A second resident workgroup uses the other half (SIMD 1/3), reaching all four SIMDs. This is why CU mode and WGP mode can show the same high-grid aggregate occupancy while placing a single workgroup differently.

## Repeated launches and occupancy

At low occupancy, placement is not pinned across launches:
- Two 256-thread workgroups produce 16 waves over two WGPs. Every wave moved between launches (`moved=16/16` per launch) as the WGP index advanced.
- One 512- or 1024-thread workgroup keeps its WGP but alternates shader engine between launches.

At high occupancy, placement is stable:
- 40 workgroups of 256 threads produce 320 waves over all 20 WGPs, 16 waves per WGP and 4 waves per SIMD. No wave moved across four launches (`moved=0/320`).
- The same high-occupancy distribution holds in CU mode once both CU halves of each WGP are populated.

A timing model that pins a logical wave position to a fixed WGP across launches matches high-occupancy kernels but not low-occupancy launches. The functional model uses the pinned mapping. The timing dispatcher rotates from the actual resource pool.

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

Overlap runtime tracks waves per active SIMD more closely than total waves. Sixteen waves over two WGPs at 2 waves/SIMD cost about the same as eight waves on one WGP. Sixteen waves on four SIMDs at 4 waves/SIMD cost more, and CU mode at 8 waves/SIMD costs more again.

WMMA-only shows the same direction: 8 waves at 2/SIMD take about 0.20 ms whether they occupy one or two WGPs, 16 waves at 4/SIMD on one WGP take about 0.39 ms, and 16 waves at 8/SIMD in CU mode take about 0.76 ms. Load-only does not follow this rule as closely because VMEM throughput and the shared completion path dominate.

## Functional and modeling boundaries

- The functional model assigns the workgroup's block index to a fixed virtual WGP/shader-array/shader-engine mapping and does not rotate placements across launches.
- The timing model fills `HW_ID1` from dispatcher allocation and per-CU topology, so SIMD and wave-slot fields follow the modeled resource pool.
- `HW_ID2` reports queue/pipeline identity and stays zero because no queue model exists.
- Functional runs validate output, metadata, roles, and ID stability, not equality with hardware IDs.

## Conclusion

- WGP-mode workgroup waves map to SIMDs in order `0, 2, 1, 3`. CU mode uses the SIMD 0/2 half for one workgroup.
- Load and WMMA roles do not change placement. They share the same SIMD and wave-slot mapping.
- Low-occupancy launches rotate placement. High-occupancy launches are stable.
- The synthetic `>4` active-load-wave threshold is not explained by same-SIMD pairing alone. Placement changes with waves per SIMD, while the load-only transition remains a separate VMEM mechanism.
- Remaining scope: `HW_ID2` queue/pipeline identity and clock-normalized timing-mode placement comparisons wait for queue and clock-domain models. Attention-shaped placement/LDS interaction belongs to the combined LDS-fed WMMA probe.

## Reproduction commands

Build both hardware probes:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build.sh
```

Run WGP-mode, CU-mode, and 512-thread hardware checks:

```bash
./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe \
  --repeat-groups 2 --loads-per-group 2 --grid-x 2 --launches 2 \
  --mode overlap --load-wave-mask 0xaa

./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe_cu \
  --wg-x 256 --repeat-groups 2 --loads-per-group 1 \
  --grid-x 1 --launches 2 --mode overlap --load-wave-mask 0xaa

./amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe \
  --wg-x 512 --repeat-groups 2 --loads-per-group 1 \
  --grid-x 1 --launches 2 --mode overlap --load-wave-mask 0xaaaa
```

Run functional and timing-model verification with placement output:

```bash
go run ./amd/tests/deterministic/gfx1151/placement_probe \
  -disable-rtm -arch rdna35 -verify -dump-placement \
  -repeat-groups 2 -loads-per-group 2 -grid-x 2 -launches 2 \
  -mode overlap -load-wave-mask 0xaa -wg-x 256

go run ./amd/tests/deterministic/gfx1151/placement_probe \
  -timing -gpu gfx1151 -disable-rtm -arch rdna35 -verify -dump-placement \
  -repeat-groups 2 -loads-per-group 2 -grid-x 2 -launches 2 \
  -mode overlap -load-wave-mask 0xaa -wg-x 256

go run ./amd/tests/deterministic/gfx1151/placement_probe \
  -timing -gpu gfx1151 -disable-rtm -arch rdna35 -verify -dump-placement \
  -repeat-groups 2 -loads-per-group 1 -grid-x 1 -launches 2 \
  -mode overlap -load-wave-mask 0xaa -wg-x 256 \
  -fatbin-object amd/tests/deterministic/gfx1151/placement_probe/hip/build/placement_probe_cu.cuda.o
```
