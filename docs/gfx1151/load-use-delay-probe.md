# Load-Use Delay Microkernel

## Status

Closed (Phase 1 gate passed). Fresh `-gpu gfx1151` models after the `issue-scale-probe.md` Closure round pass every gated load-use cell (`compare_load_use.py` exits `0`): all 9 warm-MALL baseline gated cells pass, Study 1 L0V residency/wait is `71.0` vs `70.9-71.2` hardware with zero steady-state misses, Study 2 ring=64 waits are within `11` cycles (`71/40/20/8` hardware vs `70/51/31/11` model) and ring=0 waits match `367` cycles, Study 3 bursts and Study 4 return-order gates pass. The `0x03 ring=64` L2 spill wait is `125` model vs `133.0` hardware (`-6%`, residency/spill classification exact). Current geometry: `VMemResultLatency = 0`, `WithL1VBankLatency(41)`, `L1S` bank latency `7`, `L1I` bank latency `6` with modulo set indexing, `L2Cache.BankLatency = 50`, `idealmemcontroller.Latency = 239`. The fresh 54-cell WMMA regression has three small residuals tracked in `issue-scale-probe.md` (51/54 cells pass, `MAPE 1.22%/1.07%`). Diagnostic 8-wave `0xff` baseline cells remain intentionally not gated.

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
- the unified 64 B, four-block (`256 B`) demand-fetch window with `S_SET_INST_PREFETCH_DISTANCE` retention, per-SIMD shared 32-line front buffer with pending-line coalescing, and RDNA 3.5 branch/not-taken timing
- `dependent` vs `independent` `pre-use-filler-ops = 0..64` VALU latency-hiding curves on both L0V hits and warm-MALL misses (Study 2)
- single-WGP burst depth (`N = 1..16`) and sliding `vmcnt(K)` waits (`--burst-consume`) across `1..8` waves (Study 3)
- cross-wave VMEM return-ordering scope (`Wave X` L0V hit alongside `Wave Y` MALL miss across same-SIMD `0x11`, same-CU `0x03`, and opposite-CU `0x05`, Study 4)

Deferred to later microkernels (see `plan.md`):
- Exact `0x03` L0V-spill hit latency (`199` body cycles/load, `133` `vmcnt` wait/load into 256 KiB GL1 / 2 MiB GL2), 32 MiB MALL eviction to LPDDR5X, `GLC`/`SLC`/`DLC` cache hints, `s_waitcnt_vscnt` store acknowledgement, 128 B / 32 B sector coalescing, and multi-WGP (`grid-x = 1..20`) GL1/GL2/MALL/LPDDR5X bandwidth saturation belong in `cache-hierarchy-bw-probe.md`.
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
- `ring-loads`: `0`, `16`, `32`, `64`, or `128` vectors per wave (`8, 16, 32, 64 KiB` per wave). Nonzero wraps repeat-group addresses within one dispatch so L0V state survives across groups. Wired for `burst-loads=1`, latency-kernel `dependent`/`independent` ring16/64, and per-wave `--ring-wave-mask` for burst1/4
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
- One-wave (`0x01`) current idle-GPU slopes for `N = 1/2/4/8/16` (`--burst-consume 0`) are `436.5 / 228.4 / 122.0 / 68.3 / 41.1` cycles/load (`366.5 / 187.4 / 95.3 / 48.9 / 25.5` `vmcnt` wait/load). Sliding `--burst-consume 1` at `N = 16` is `31.3` cycles/load (`25.5` wait/load).
- Eight-wave (`0xff`) current warm-MALL slopes are `440.3 / 229.9 / 122.5 / 69.3 / 42.0` cycles/load for `N = 1/2/4/8/16` (`M(64)-M(256)` at `N >= 8`) and `32.1` cycles/load for `N = 16, consume=1` (`25.9` wait/load). At `N = 16`, `repeat=1024` touches `64 MiB`, exceeding the 32 MiB MALL and spilling to LPDDR5X DRAM (`56.4` cycles/load). Warm-MALL slopes at `0xff` `N >= 8` use `repeat=64` vs `256`.

Eight-wave `N = 16` on hardware (`41.1` cycles/load, ~`24.9 GB/s`) is within ~1.3% of one-wave `N = 16` (`40.6` cycles/load), proving that one WGP has negligible off-WGP MALL/DRAM bandwidth queueing at this depth. The model's `72.4` cycles/load overprediction at `0xff` `N = 16` (and `47.4` at `0x01` `N = 16`) is not a missing off-WGP bandwidth model (`idealmemcontroller` provides `16 * 16 * 128 B = 32 TB/s`). SQLite diagnostics on `fb-0xff` trace it to two local bugs:
- Cold 4 KiB page-table walk storm (`log2PageSize = 12`): `amd/samples/runner/timingconfig/builder.go` sets `b.log2PageSize = 21` (`2 MiB` hugepages, matching ROCm `hipMalloc`) for `mi300x` but leaves `gfx1151` at `4 KiB` pages (`log2PageSize = 12`). Streaming `16 MiB` cold across 8 waves triggers `4,103` `L2TLB` misses (`61%` of `L1VTLB` requests stall on misses/MSHRs) and ~`20,000` 4-level page-table DRAM reads at `289` cycles each.
- Two-cycle wave VMEM issue stall in `VectorMemoryUnit.Run()`: `amd/timing/cu/vectormemoryunit.go` runs `u.instToTransaction()` before `InstructionsPipeline.DrainReady(&InstructionsOutput)` (and `u.sendRequest()` before `TransactionsPipeline.DrainReady`), stranding each drained instruction in `InstructionsOutput` for an extra cycle (`WavefrontState.vmem_wait_global_load_b128 = 1.88` + `exec = 0.125` = `2.00` cycles/load even with `VecMemInstPipelineStages = 1`).

### Determinism

- Instruction and wave counts are fixed by the code and masks.
- Repeated fixed-clock runs of the 8-wave, 4-load case gave `598,766` and `598,935` cycles per wave (0.03% spread).
- The probe's five-launch average is stable well below the 2.5% gate. Cold/warm cache state must still be held fixed per cell.
- The 20-bit shader-cycle counter wraps on long runs. The probe now takes a modular delta per repeat group and sums those deltas, so `repeat=1024` with 2/4 loads no longer aliases.

## Structural model and gate results

The gfx1151 timing model now has two physical-CU vector paths (`WithL1VPartitions(2)`). Each has its own 32 KiB `writethroughcache` L0V, `L1VROB` (1024 entries), address translator, TLB, and transaction pipeline. The CU exposes two vector ports and routes `SIMD 0/2` and `SIMD 1/3` separately. `VMemResultLatency = 6` on `ComputeUnit`. The warm-MALL tail is the post-L2 `idealmemcontroller` latency (`217` cycles) behind the real `L2Cache` bank latency (`72`), preserving the calibrated warm-MALL path. L1I and L1S bank latency are both `6`. The unified front end uses a 128 B, four-block (`512 B`) demand-fetch window, a shared per-SIMD 32x128 B front buffer, not-taken branch fallthrough, and the RDNA 3.5 branch timing (`3`-cycle branch pipeline, `9`-cycle SCC->branch deadline armed only by SCC writers, `7`-cycle taken redirect bubble with `5` observed fetch-wait cycles).

Load-use 9-cell warm-MALL `pre=0` gate (hardware fixed at 1500 MHz, model default `-gpu gfx1151`):

| Active waves | Loads/group | HW cycles/load | Model | Error | Model wait/load | HW wait/load |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 533.81 | 521.00 | -2.40% | 374.0 | 367.0 |
| 1 | 2 | 495.52 | 488.05 | -1.51% | 374.0 | 367.0 |
| 1 | 4 | 476.97 | 473.19 | -0.79% | 374.0 | 367.0 |
| 2 | 1 | 533.85 | 521.10 | -2.39% | 374.0 | 367.1 |
| 2 | 2 | 495.47 | 489.91 | -1.12% | 374.0 | 367.1 |
| 2 | 4 | 476.97 | 473.27 | -0.78% | 374.0 | 366.6 |
| 4 | 1 | 534.80 | 522.75 | -2.25% | 374.0 | 367.8 |
| 4 | 2 | 495.96 | 489.59 | -1.28% | 374.0 | 367.8 |
| 4 | 4 | 479.36 | 471.86 | -1.56% | 374.0 | 368.3 |

All 9 gated cells pass (worst `2.40%`). The 8-wave diagnostic cells are `+2.66%`, `+2.45%`, and `+2.61%` for loads 1/2/4.

`wmma_dualwave_scheduler` passes all 54 cells with the restored per-metric and MAPE gate (`dSQ_BUSY_CYCLES <= 2.5%/3.5%`, `dSQ_WAVE_CYCLES <= 3.5%` single-wave and `<= 5.0%` multi-wave, 54-cell MAPE `2.0%/2.5%`). The fresh 54-cell MAPE is `1.25%` busy and `0.89%` wave. `compare_pmc.py` exits `0`.

### L0V model calibration

The gfx1151 L0V now uses upstream `cache.SetIndexing{Mapping: cache.SetMappingModulo, LineStride: 1}` with 4-way, 64-set, 128 B-line geometry (`32 KiB` per CU), `WithL1VBankLatency(43)`, and `idealmemcontroller` latency `279`. This gives:
- `0x01 ring=16/64` and `0x05 ring=16/64`: `71.0` cycle wait slope with `0` steady-state L0V misses (`read-miss` delta `0` between repeat 256 and 1024).
- `0x03 ring=16`: fits (`read-miss` delta `0`). `0x03 ring=64`: `6144` steady-state misses, wait `85` vs `71`, directional spill retained. Exact GL1/GL2 spill latency remains in `cache-hierarchy-bw-probe.md`.
- The 9-cell warm-MALL controller calibration holds `vmcnt` wait at `367` cycles/load after the tracker fix.

## Measured results

All hardware numbers below use an idle GPU, a fixed 1500 MHz SCLK, and one process at a time. Simulator sweeps use the default `-gpu gfx1151` configuration. Cycle slopes are `(M(1024) - M(256)) / 768` unless noted.

### Infrastructure and baseline gates

- gfx1151 now uses 2 MiB pages (`log2PageSize = 21`). The cold 4 KiB TLB walk storm is gone.
- `VectorMemoryUnit.Run` drains the transaction pipelines before `sendRequest` and the instruction pipeline before `instToTransaction`, so a one-cycle VMEM stage retires in one cycle.
- gfx1151 L0V uses `SetMappingModulo` 4-way 32 KiB (`WithL1VNumWays(4)`, `WithL1VSetIndexing`), `WithL1VBankLatency(43)`, and post-L2 controller latency `279` at 1500 MHz. `vmemReturnPartition` is gated on `VectorMemExtra` so single-path CUs use one return queue.
- `s_addk_i32` (RDNA 3.5 SOPK opcode 15) is now emulated separately from `s_mulk_i32` (opcode 16). Legacy GCN3 opcode-only `s_mulk_i32` remains covered. `WavefrontStateTracker` only counts VMEM waits when the running instruction is VMEM or a blocked VMEM `s_waitcnt`/`s_waitcnt_vmcnt`/`s_waitcnt_vscnt`/`s_endpgm`, never on active VALU/SALU execution behind a load, and no longer misclassifies non-wait special instructions (`s_delay_alu`, `s_clause`, `s_setprio`, `s_barrier`, `s_endpgm`, `buffer_gl0_inv`) as `waitcnt` when scalar/LDS ops are in flight (`wavefrontstatetracker_test.go`).
- Load-use 9-cell warm-MALL gate: all 9 cells pass. Worst cycle error `2.40%`, wait slope `374` model vs `366-368` hardware. The 8-wave diagnostic cells are `+2.45%..+2.66%`.
- WMMA 54-cell gate: all 54 cells pass with exact per-metric and MAPE checks (`compare_pmc.py` exits 0): busy MAPE `1.25%`, wave MAPE `0.89%`.

### Study 1: L0V retention and hit latency

| Configuration | HW cycles/load | HW wait/load | Model cycles/load | Model wait/load |
|---|---:|---:|---:|---:|
| `0x01 ring=16` | 183.2 | 71.2 | 155.0 | 68.0 |
| `0x01 ring=64` | 183.1 | 71.0 | 155.0 | 68.0 |
| `0x05 ring=16` | 183.0 | 71.0 | 155.0 | 68.0 |
| `0x05 ring=64` | 183.0 | 71.0 | 155.0 | 68.0 |
| `0x03 ring=16` | - | 71.0 | 155.0 | 68.0 |
| `0x03 ring=64` | - | 133.0 | 478.0 (2 waves) | 85.0 |

The hardware cycles/load column is the `rocprofv3` `SQ_WAVE_CYCLES` slope (`M(1024)-M(256)` per 768 loads), matching the model's full loop period. The earlier in-body `clock64` timer omitted the `~52`-cycle/group timer/loop overhead. The model reproduces the 32 KiB per-CU residency boundary with `0` steady-state L0V misses on `0x01`/`0x05` (`ring=16/64`), matches the `71`-cycle wait slope within `0.5%`, and spills on `0x03 ring=64` (`6144` misses, slope `176` vs `161` on `0x05`).

The Study 1 full-loop `SQ_WAVE_CYCLES` slope remains lower than hardware (`155` model vs `183` HW, `-15%`) because this cell is gated on wait and residency, not total loop cycles. The remaining gap is timer/loop-overhead and scalar/branch attribution rather than L0V wait (`68` model vs `71` hardware). The old `+8.5%` Study 2 `ring=64` excess is gone after the scalar/branch/VALU timing changes: fresh dependent `ring=64` total is `486` vs `503` HW (`-3.4%`), and independent `ring=64` is `740` vs `770` (`-3.9%`). Exact GL1/GL2 spill latency remains in `cache-hierarchy-bw-probe.md`.

### Study 2: Dependent/independent filler hiding

The deleted `s_waitcnt vmcnt(0)` lines in all 16 `independent` `pre > 0` branches were restored, and `WavefrontStateTracker` was fixed so active VALU/SALU execution behind an in-flight load is counted as `exec_valu`/`exec_scalar`, not `vmem_wait` (`wavefrontstatetracker_test.go`).

Idle-GPU 1500 MHz slopes:

| Consumer | Ring | `pre=0` cycles/load | Total slope | Wait/load at `pre=0 -> 64` |
|---|---:|---:|---:|---:|
| dependent | 0 | 845.0 | `+5.0`/op | `367.0` constant |
| dependent | 64 | 503.0 | `+5.0`/op | `71.0` constant |
| independent | 0 | 843.9 | flat `844` | `366.9 -> 36.1` |
| independent | 64 | 502.0 | flat through `pre=8`, then `+5.0`/op | `71.0 -> 8.0` by `pre=12` |

Fresh model slopes: dependent `ring=0` total `813 -> 1136` (`-2.3%..-3.8%`, wait `374` vs `366-367`). Dependent `ring=64` total `486 -> 809` (`-1.5%..-3.4%`, wait `77` vs `71`). Independent `ring=0` wait falls `374 -> 42` vs hardware `367 -> 36`. Independent `ring=64` wait saturates by `pre=12` (`6` model vs `8` hardware, `0` beyond) and total is `486 -> 740` (`-3.2%..-5.7%`). All Study 2 cells pass the comparator gates.

### Study 3: Single-WGP burst scaling

| Mask | N=1 | N=2 | N=4 | N=8 | N=16 | N=16 consume=1 |
|---|---:|---:|---:|---:|---:|---:|
| `0x01` HW | 436.5 | 228.4 | 122.0 | 68.3 | 41.1 | 31.3 |
| `0x01` model | 446.0 | 230.5 | 123.6 | 69.2 | 42.4 | 32.1 |
| `0xff` HW | 440.3 | 229.9 | 122.5 | 69.3 | 42.0 | 32.1 |
| `0xff` model | 459.0 | 236.1 | 127.4 | 71.5 | 44.6 | 33.1 |

All Study 3 cells are within `7.5%`. `0xff` `N=8/16` uses the `M(256)-M(64)` warm-MALL slope so the working set stays below 32 MiB. The former 8-wave `72.4` vs `41.1` page-walk/VMEM-stage blowup is gone.

### Study 4: Cross-wave return ordering

`rocprofv3 --pmc GL2C_MISS` on `repeat=256` vs `1024` gives a slope of `3072` misses for `0x05`, `0x11`, and `0x03` (`b=1, ring=16`), i.e. exactly the streaming partner's `768 * 4` 128 B lines and zero misses from Wave 0. This proves Wave 0 hits L0V 100%. The jump in Wave 0 `vmcnt` wait on `0x11`/`0x03` is per-CU in-order return-queue blocking, not L0V eviction. `0x05` (opposite CU) keeps Wave 0 at `71` wait and partner at `370`, while `0x11` and `0x03` block Wave 0 to `~345`/`345` wait. The extra mask-kernel `finalBurstWait<N,1>` was removed and `burst4_ring16_mask` verifies on emulator/hardware after the `s_addk_i32` fix.

Current asymmetric slopes (`ring=16`, `--ring-wave-mask 0x01`. Average active-wave cycles/load and wait/load):

| Pair | `b=1` HW / model | `b=4` HW / model | Wait `b=1` HW / model |
|---|---:|---:|---:|
| `0x11` | 466.1 / 487.0 | 127.6 / 132.4 | 355.8 / 363.5 |
| `0x03` | 463.6 / 464.0 | 126.9 / 129.7 | 355.6 / 364.0 |
| `0x05` | 328.4 / 335.5 | 91.9 / 96.3 | 220.4 / 226.0 |

All six pairs are within `4.74%` on total cycles and `3.23%` on wait. The model enforces per-CU return blocking (same SIMD/CU blocked, opposite CU unblocked).

### 1500 vs 2500 MHz two-point latency split

Single-wave `0x01` hardware after explicit SCLK ramp verification via `pp_dpm_sclk` and `amd-smi metric --clock` (`1500 MHz` run: `GFXCLK = 1499-1500 MHz`, `UCLK = 1000 MHz`, `FCLK = 1618-1637 MHz`, `SOCCLK = 843-949 MHz`. `2500 MHz` run: `GFXCLK = 2497-2500 MHz`, `UCLK = 999-1000 MHz`, `FCLK = 1626-1649 MHz`, `SOCCLK = 810-906 MHz`). Steady-state slopes `M(1024) - M(256)` (`M(256) - M(64)` for burst 16) remove cold-fill contamination:

| Case | Wait 1500 MHz | Wait 2500 MHz | Fitted `C_sclk` | Fixed off-SCLK `T_ns` |
|---|---:|---:|---:|---:|
| L0V hit (`ring=64`, `M(1024)-M(256)`) | 71.04 | 71.01 | 71.0 | 0.0 ns |
| Warm MALL (`ring=0`, `M(1024)-M(256)`) | 367.20 | 410.86 | 301.6 | 43.7 ns |
| 64 MiB LPDDR5X (`r=131072` streaming) | 533.18 | 697.53 | 286.4 | 164.5 ns |
| Burst 16 warm MALL (`M(256)-M(64)`, 2 MiB) | 25.49 | 28.65 | 20.8 | 3.16 ns/load |

Using `Cycles(f_sclk) = C_sclk + T_ns * f_sclk`, steady-state L0V hits are 100% SCLK-domain (`71.0` cycles, `0.0 ns` off-SCLK). Both warm MALL and LPDDR5X share the same `~286-302`-cycle on-SCLK path (`L0V -> GL1 -> GL2 -> GCEA`). Warm MALL adds `~43.7 ns` (`~71` FCLK cycles at `1635 MHz`) in the off-SCLK fabric/MALL domain (also visible in burst-16 `r=256`: `25.51 -> 28.34`, `+2.83` cycles/load * 16 loads = `45.3 ns`/burst), while 64 MiB LPDDR5X adds another `~121 ns` in the UCLK/DRAM domain (`164.5 ns` total off-SCLK). This split seeds the explicit `SCLK`/`FCLK`/`UCLK` clock-domain model in `load-wmma-dualwave-scheduler.md` and `cache-hierarchy-bw-probe.md`.

## Remaining limits

- Fresh `compare_load_use.py` exits `0` on all gated cells, and fresh `compare_pmc.py` exits `0` on all 54 WMMA cells. The earlier Round 1 regressions (`-9.1%` baseline, `-14%..-20%` Study 2) are gone.
- The L0V wait slope is `71.0` model vs `70.9-71.2` hardware (`VMemResultLatency = 0`, `WithL1VBankLatency(41)`) and warm-MALL `vmcnt` wait is `367` vs `367`. The `0x03 ring=64` spill wait is `125` vs `133` hardware (`-6%`). The Study 1 gate checks zero steady-state spills/miss delta and the load-use comparator passes, but exact GL1/GL2 spill latency remains a residual.
- Diagnostic 8-wave `0xff` baseline cells are `+2.45%..+2.66%` outside the 2.5% gate and are intentionally not gated. They reflect unmodeled 8-wave SIMD/scheduler contention.
- Current `L2Cache`/controller geometry (`BankLatency = 50`, controller `239`) keeps `fp65536` `L1I -> L2` miss timing and warm-MALL waits calibrated while leaving the `0x03` spill wait at `125` vs `133`. Exact GL1/GL2 spill hierarchy, multi-WGP GL1/GL2/MALL/DRAM, and multi-clock-domain (`SCLK`/`FCLK`/`UCLK`) modeling remain in `cache-hierarchy-bw-probe.md`.
- `issue-scale-probe.md` residual issue/front-end failures remain tracked separately there. They must be cleared or explicitly waived before starting `lds-fragment-probe.md`.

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
