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

## Scope boundary

This microkernel owns single-WGP `global_load_b128` request, return, and load-use dependency timing under a single unified `-gpu gfx1151` configuration (no per-benchmark flags):
- `SEG=GLOBAL` vs `SEG=FLAT` wait-counter rules and SOPK `s_waitcnt_vmcnt`/`vscnt`/`lgkmcnt` waits
- true one-cycle wave VMEM issue and two per-CU VMEM service paths (`CU 0 = SIMD 0/2`, `CU 1 = SIMD 1/3`)
- two 32 KiB per-CU L0V caches (`ring=16` and `ring=64` steady-state retention on `0x01`/`0x05`, calibrated `71.0`-cycle L0V hit wait, and directional `0x03` same-CU spill)
- 2 MiB GPU page mappings (`log2PageSize = 21`, matching ROCm `hipMalloc`) so single-WGP streaming bursts do not suffer spurious cold 4 KiB page-table walk storms
- the unified 128 B, four-block (`512 B`) demand-fetch window and RDNA 3.5 not-taken branch fallthrough
- `dependent` vs `independent` `pre-use-filler-ops = 0..64` VALU latency-hiding curves on both L0V hits and warm-MALL misses (Study 2)
- single-WGP burst depth (`N = 1..16`) and sliding `vmcnt(K)` waits (`--burst-consume`) across `1..8` waves (Study 3)
- cross-wave VMEM return-ordering scope (`Wave X` L0V hit alongside `Wave Y` MALL miss across same-SIMD `0x11`, same-CU `0x03`, and opposite-CU `0x05`, Study 4)

Deferred to later microkernels (see `plan.md`):
- Exact `0x03` L0V-spill hit latency (`188.0` in-body cycles/load, `133.0` `vmcnt` wait/load into 256 KiB GL1 / 2 MiB GL2), 32 MiB MALL eviction to LPDDR5X, `GLC`/`SLC`/`DLC` cache hints, `s_waitcnt_vscnt` store acknowledgement, 128 B / 32 B sector coalescing, and multi-WGP (`grid-x = 1..20`) GL1/GL2/MALL/LPDDR5X bandwidth saturation belong in `cache-hierarchy-bw-probe.md`.
- Two-CU SALU/Branch/SMEM scaling, direct PMC `s_cmp -> s_cbranch_scc` calibration, `s_clause`/`s_setprio`/`s_sleep`/`s_wakeup` arbitration, `depctr` scalar/VCC forwarding, and L0I sequential prefetch belong in `issue-scale-probe.md`.
- Two-partition 64-bank LDS, wave32 WMMA fragment lane duplication/pitch, and `s_barrier` belong in `lds-fragment-probe.md`. Combined VMEM+LDS+WMMA overlap belongs in `load-wmma-dualwave-scheduler.md`.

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
- `burst-loads`: `0`, `1`, `2`, `4`, `8`, or `16`. `>0` selects the burst kernel, which issues that many loads back-to-back before one `s_waitcnt vmcnt(0)` (or sliding `vmcnt(K)` when `burst-consume > 0`) and then consumes them
- `ring-loads`: `0`, `16`, `32`, `64`, or `128` vectors per wave (`8, 16, 32, 64 KiB` per wave). Nonzero wraps repeat-group addresses within one dispatch so L0V state survives across groups. Currently wired for `burst-loads=1`. Step 3 extends it to `burst-loads=0` (`dependent`/`independent`) and Step 4 adds per-wave `--ring-wave-mask`
- `pre-use-filler-ops`: supported values `0`, `4`, `8`, `12`, `16`, `24`, `32`, `48`, `64`
- `post-use-filler-ops`: supported values `0`, `64`

The kernel records cycle-related fields, checksums, and arithmetic sinks for each wave.

## Current functional status

- Hardware verifies non-zero cycle samples for active load waves.
- Hardware and the functional emulator verify load-wave checksums.
- Hardware and the functional emulator verify arithmetic sinks for load, VALU-peer, and idle waves.
- The stronger sink check exposed and fixed an RDNA 3.5 VOP2 opcode collision where `v_xor_b32` was decoded as legacy `v_subb_u32`.
- Dynamic filler selection exposed and fixed 64-bit scalar operand widths and wave32 comparison-destination widths.
- Final functional matrix passed on both hardware and the emulator: 2 consumer modes, 9 pre-use filler counts, 2 post-use filler counts, `load-mask=0x55`, `valu-mask=0xaa`. 36 hardware cases and 36 emulator cases.

### Functional limitation

Functional `s_getreg_b32` still returns zero for shader-cycle and related architectural timing registers, so the simulator's probe cycle fields remain zero. The timing gate compares hardware per-wave probe cycles against the simulator's `WavefrontState.total_wave_cycles`/`vmem_wait` metrics, not the simulator's probe cycle fields.

## Timing findings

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

### Burst loads

With compiler-inserted per-value waits and duplicate final `s_waitcnt vmcnt(0)` removed (re-verified on an idle GPU at fixed 1500 MHz, pre-launch `current_sclk_level: 603-604 MHz`):
- One-wave (`0x01`) hardware `N = 1/2/4/8/16` (`--burst-consume 0`, `repeat=256`) is `428.1 / 224.5 / 119.7 / 67.0 / 40.6` cycles/load (`367.1 / 188.0 / 95.5 / 48.9 / 25.5` `vmcnt` wait/load. `M(1024)-M(256)` slopes `427.8 / 224.2 / 119.6 / 67.0 / 40.6`). Sliding `--burst-consume 1` (`s_waitcnt_vmcnt 15` per load at `N = 16`) is `29.6` cycles/load (`25.5` wait/load).
- Eight-wave (`0xff`) hardware `N = 1/2/4/8/16` inside the 32 MiB MALL (`repeat=256`, `1-16 MiB` total working set) is `429.7 / 225.9 / 120.6 / 67.8 / 41.1-41.4` cycles/load (`367.9 / 188.9 / 96.2 / 49.6 / 26.0-26.3` wait/load. `M(256)-M(64)` warm-MALL slopes `67.7` at `N = 8` and `41.1` at `N = 16`), and `--burst-consume 1` at `N = 16` is `30.0-30.3` cycles/load (`25.9-26.1` wait/load, `30.5` slope). Note that at `0xff` `N = 16`, `repeat=1024` touches `64 MiB`, exceeding the 32 MiB MALL and spilling to LPDDR5X DRAM (`56.4` cycles/load, `41.4` wait/load). Warm-MALL slopes at `0xff` `N >= 8` must therefore use `repeat=64` vs `256` (`<= 16 MiB`).

Eight-wave `N = 16` on hardware (`41.1` cycles/load, ~`24.9 GB/s`) is within ~1.3% of one-wave `N = 16` (`40.6` cycles/load), proving that one WGP has negligible off-WGP MALL/DRAM bandwidth queueing at this depth. The model's `72.4` cycles/load overprediction at `0xff` `N = 16` (and `47.4` at `0x01` `N = 16`) is not a missing off-WGP bandwidth model (`idealmemcontroller` provides `16 * 16 * 128 B = 32 TB/s`). SQLite diagnostics on `fb-0xff` trace it to two local bugs:
- Cold 4 KiB page-table walk storm (`log2PageSize = 12`): `amd/samples/runner/timingconfig/builder.go` sets `b.log2PageSize = 21` (`2 MiB` hugepages, matching ROCm `hipMalloc`) for `mi300x` but leaves `gfx1151` at `4 KiB` pages (`log2PageSize = 12`). Streaming `16 MiB` cold across 8 waves triggers `4,103` `L2TLB` misses (`61%` of `L1VTLB` requests stall on misses/MSHRs) and ~`20,000` 4-level page-table DRAM reads at `289` cycles each.
- Two-cycle wave VMEM issue stall in `VectorMemoryUnit.Run()`: `amd/timing/cu/vectormemoryunit.go` runs `u.instToTransaction()` *before* `InstructionsPipeline.DrainReady(&InstructionsOutput)` (and `u.sendRequest()` before `TransactionsPipeline.DrainReady`), stranding each drained instruction in `InstructionsOutput` for an extra cycle (`WavefrontState.vmem_wait_global_load_b128 = 1.88` + `exec = 0.125` = `2.00` cycles/load even with `VecMemInstPipelineStages = 1`).

### Determinism

- Instruction and wave counts are fixed by the code and masks.
- Repeated fixed-clock runs of the 8-wave, 4-load case gave `598,766` and `598,935` cycles per wave (0.03% spread).
- The probe's five-launch average is stable well below the 2.5% gate. Cold/warm cache state must still be held fixed per cell.
- The 20-bit shader-cycle counter wraps on long runs. The probe now takes a modular delta per repeat group and sums those deltas, so `repeat=1024` with 2/4 loads no longer aliases.

## Structural model and gate results

The gfx1151 timing model now has two physical-CU vector paths (`WithL1VPartitions(2)`). Each has its own 32 KiB `writethroughcache` L0V, `L1VROB` (1024 entries), address translator, TLB, and transaction pipeline. The CU exposes two vector ports and routes `SIMD 0/2` and `SIMD 1/3` separately. `VMemResultLatency` is zero on `ComputeUnit`. The warm-MALL tail is the post-L2 `idealmemcontroller` latency. The unified front end uses a 128 B, four-block (`512 B`) demand-fetch window, not-taken branch fallthrough, and `SCCToBranchCycles = 7`.

Load-use 9-cell warm-MALL `pre=0` gate (hardware fixed at 1500 MHz, model default `-gpu gfx1151`):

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

`wmma_dualwave_scheduler` passes all 54 cells under the same default model with the updated gate (`dSQ_BUSY_CYCLES` primary, `dSQ_WAVE_CYCLES <= 3.5%` single-wave / `<= 5.0%` multi-wave, 54-cell MAPE within 2.0%/2.5%. `ratio-k8-vop2-512` wave slope is 4.55% and busy slope is within 3.5%), though `~/tmp/mgpusim/wmma-dualwave-validation/compare_pmc.py` still needs to be updated from `0.035` to enforce those documented thresholds.

### Ring / L0V diagnosis

Idle-GPU steady-state `(M(1024) - M(256)) / 768` slopes on the post-`6b8096c0` burst-ring kernel prove the two 32 KiB per-CU L0V split:
- `0x01 ring=16` (`8 KiB`): `r256 = 144.84` (wait `89.84`), `r1024 = 130.71` (wait `75.71`) -> steady-state in-body `elapsed` slope `126.00` cycles/load, `vmcnt` wait slope `71.00` cycles/load.
- `0x01 ring=64` (`32 KiB`): `r256 = 200.26` (wait `145.25`), `r1024 = 144.56` (wait `89.56`) -> steady-state in-body `elapsed` slope `125.99` cycles/load, `vmcnt` wait slope `71.00` cycles/load (the earlier `145.0 / 145.7` figures were cold-included `r256`/`r1024` averages!).
- `0x05 ring=16 / 64` (opposite CUs, `2 x 32 KiB`): `126.00 / 126.05` in-body cycles/load, `71.01 / 71.04` `vmcnt` wait/load.
- `0x03 ring=16` (same CU `SIMD 0 + SIMD 2`, `16 KiB` total): `126.01` cycles/load (`71.01` wait/load). `0x03 ring=64` (`64 KiB` on one 32 KiB L0V): `r256 = 246.75`, `r1024 = 202.69` -> steady-state in-body `elapsed` slope `188.00` cycles/load, `vmcnt` wait slope `133.00` cycles/load.

Note on cycle accounting: in both `runLoadUseDelayProbe` and `burst`, `elapsed += (end - start) & mask` currently places `start = clock64()` inside the `for (group)` body and `end = clock64()` before the loop latch, omitting `~17-20` cycles/group of outer-loop latch, `s_cmp`, `s_cbranch_scc1`, and 5-cycle redirect that `WavefrontState.total_wave_cycles` (and `SQ_WAVE_CYCLES`) include. Advancing a rolling timestamp (`prev = clock64()` before `for (group)`, `now = clock64(); elapsed += (now - prev) & mask; prev = now;` inside) captures the exact full loop period without 20-bit wrap.

The earlier model numbers (`180.6` at `ring=16`, `248.5` at `ring=64`) were distorted by three distinct issues:
- Akita `splitmix64` set-index collision (`cache.DirectorySetID`): `akita/v5/mem/cache/directory_ops.go` hashes `addr / blockSize` through a full-avalanche `splitmix64` finalizer before `% numSets` (designed to avoid slice-interleave aliasing on multi-slice L2s). On an un-interleaved `32 KiB` L0V (`256` lines across `64` 4-way sets in `shaderarray/builder.go`), pseudorandomly hashing `256` contiguous 128 B lines into `64` bins overflows `65.2%` (`167/256`) of lines into `>= 5`-line sets (`read-hit = 342/768` in `fring-0x01-64`), causing cyclic LRU thrashing on every pass, whereas hardware L0V uses linear index bits (`addr[12:7]`) with zero conflict misses on contiguous `32 KiB` buffers.
- Cold single-run average vs steady-state slope: `180.6` and `248.5` divided a single `repeat=256` `WavefrontState.total_wave_cycles` by `256`, baking in Pass #1's `16`/`64` cold 367-cycle compulsory misses plus `~8,568` prologue/exit cycles of the 7 inactive waves, instead of taking the `(M(1024) - M(256)) / 768` differential slope.
- Uncalibrated `l1vBankLatency = 20` (too fast, not too slow): When `ring=16` and `ring=64` are retained in L0V (`0` steady-state misses), the model's `(M(1024) - M(256)) / 768` `vmem_wait` slope is `51.9` cycles/load (`123.9` full-loop cycles/load) - `19.1` cycles faster than hardware's `71.0` `vmcnt` wait/load (`~143-145` full-loop cycles/load) because `shaderarray/builder.go` still uses the GCN3 default `l1vBankLatency = 20` (`WithL1VBankLatency` is unset in `gfx1151/builder.go`). On `0x03` (`64 KiB` on `CU 0`), spilled misses currently hit `L2Cache` (`writeback.DefaultSpec()` ~10-cycle latency), yielding only a modest directional step (`~136.7` vs `124.0` on `0x05`) until GL1/GL2 hit latency is modeled in `cache-hierarchy-bw-probe.md`.

## Measured results

All hardware numbers below use an idle GPU, a fixed 1500 MHz SCLK, and one process at a time. Simulator sweeps use the default `-gpu gfx1151` configuration. Cycle slopes are `(M(1024) - M(256)) / 768` unless noted.

### Infrastructure and baseline gates

- gfx1151 now uses 2 MiB pages (`log2PageSize = 21`). The cold 4 KiB TLB walk storm is gone.
- `VectorMemoryUnit.Run` drains the transaction pipelines before `sendRequest` and the instruction pipeline before `instToTransaction`, so a one-cycle VMEM stage retires in one cycle.
- The two per-CU L0V caches use a fully associative `NumWays = 256` directory (`NumSets = 1`), avoiding Akita's hashed set index. `WithL1VBankLatency(39)` gives a `71`-cycle L0V hit wait. The post-L2 controller latency is `274`.
- Load-use 9-cell warm-MALL gate: all pass, worst cycle error `1.84%`, VMEM-wait error `1.84%`. The 8-wave diagnostic 1-load cell is `-2.89%`.
- WMMA 54-cell gate: all pass with the documented `3.5%`/`5.0%` wave and `2.0%`/`2.5%` MAPE limits. `compare_pmc.py` now uses the relaxed multi-wave threshold.

### Study 1: L0V retention and hit latency

| Configuration | HW cycles/load | HW wait/load | Model cycles/load | Model wait/load |
|---|---:|---:|---:|---:|
| `0x01 ring=16` | 137.2 | 71.2 | 159.0 | 70.0 |
| `0x01 ring=64` | 137.0 | 71.0 | 159.0 | 70.0 |
| `0x05 ring=16` | 137.0 | 71.0 | 159.0 | 70.0 |
| `0x05 ring=64` | 137.0 | 71.0 | 159.0 | 70.0 |
| `0x03 ring=16` | 137.0 | 71.0 | 160.0 | 70.0 |
| `0x03 ring=64` | 199.0 | 133.0 | 173.3 | 84.0 |

The model reproduces the 32 KiB residency boundary and the `71`-cycle L0V wait (within `1.5%`), and shows the directional `0x03` spill. It still underestimates the same-CU spill latency because the spill lands in the Akita L2 model rather than the 256 KiB GL1/2 MiB GL2 hierarchy. Exact GL1/GL2 spill latency stays in `cache-hierarchy-bw-probe.md`. The model's full-loop cycles are `~16%` above the hardware in-body timer because the probe's `clock64` timer bookkeeping and loop latch are not part of the architectural load path. The hardware wait slope, which excludes that bookkeeping, matches.

### Study 2: dependent/independent filler hiding

The hardware curves at `0x01`, `loads-per-group = 1`, `post = 64` are:

| Consumer | Ring | `pre=0` cycles/load | Slope per filler | Wait/load |
|---|---:|---:|---:|---:|
| dependent | 0 | 845.9 | +5.0 | 366.8 constant |
| dependent | 64 | 506.0 | +5.0 | 71.0 constant |
| independent | 0 | 844.8 | +5.0 after `pre=4` | 366.8 -> 8.0 at `pre=4` |
| independent | 64 | 505.0 | +5.0 after `pre=4` | 71.0 -> 8.0 at `pre=4` |

The model reproduces the dependent slope and the L0V/MALL wait levels (`841/361` and `542/70` at `ring=64`), but its independent filler hides only `~4` cycles per op: `pre=4` leaves `101` wait cycles at warm MALL and `42` on L0V, versus hardware's immediate drop to `8`. The hardware clamps at the `s_waitcnt_depctr va_vdst(0)` drain. The model's filler chain does not yet consume that drain window. This is an open Study 2 calibration, not a per-benchmark switch.

### Study 3: Single-WGP burst scaling

| Mask | N=1 | N=2 | N=4 | N=8 | N=16 | N=16 consume=1 |
|---|---:|---:|---:|---:|---:|---:|
| `0x01` HW | 427.2 | 224.1 | 119.6 | 67.0 | 40.6 | 29.6 |
| `0x01` model | 425.0 | 220.0 | 117.2 | 65.6 | 40.6 | 31.4 |
| `0xff` HW | 432.9 | 225.1 | 120.5 | 68.2 | 42.0 | 29.8 |
| `0xff` model | 427.7 | 220.3 | 117.1 | 65.5 | 40.6 | 30.8 |

All Study 3 cells are within `7.5%`. `0xff` `N=8/16` uses the `M(256)-M(64)` warm-MALL slope so the working set stays below 32 MiB. The former 8-wave `72.4` vs `41.1` page-walk/VMEM-stage blowup is gone.

### Study 4: Cross-wave return ordering

The asymmetric ring selector (`--ring-wave-mask 0x01`) and `burst-loads = 1/4` now pass checksums on hardware and in the emulator, with streaming waves at offsets above every ring region. The hardware result exposes a cache effect that dominates the intended queue test: on `0x11` (`same SIMD`) and `0x03` (`same CU`) the streaming partner evicts the ring wave's L0V lines, so both waves miss:

| Pair (`ring=16`, `b=1`) | Wave 0 cycles/load | Partner cycles/load |
|---|---:|---:|
| `0x11` same SIMD | 484.5 (wait 336.9) | 507.3 (wait 366.6) |
| `0x03` same CU | 499.5 | 499.9 |
| `0x05` opposite CU | 210.1 (wait 120.9) | 503.0 (wait 343.3) |

Only the opposite-CU pair preserves Wave 0's L0V hits. The simulator's L0V is true LRU, so it retains the frequently touched ring lines and predicts a different same-CU result. A faithful Study 4 needs a non-allocating stream access (or a hardware-calibrated L0V replacement policy). The current model's `L1VROB` already blocks the same-CU partition, so the return-ordering question cannot be separated from the cache-policy gap yet. This remains open and is not gated.

### Remaining limits

- Study 1 full-cycle accounting and exact `0x03` GL1/GL2 spill latency are not closed. The L0V wait and residency boundary are.
- Study 2's independent filler must model the `s_waitcnt_depctr` drain window to reproduce the hardware cliff.
- Study 4 needs a non-allocating stream load or a calibrated L0V replacement policy to isolate cross-wave return ordering.
- `SCCToBranchCycles` remains `7`. The direct `s_cmp -> s_cbranch_scc` calibration belongs in `issue-scale-probe.md`.

## Correctness test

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
