# Single-WGP Burst VMEM Issue-Port and In-Flight Tracker Microkernel

## Status

Complete. All 43 gated 1500 MHz cases and 8 hardware structural invariants pass `compare_vmem_burst.py` with `0` failures and `0` residuals (`s2_b128_nowait_mall_0x33` was promoted from its earlier `<= 6.5%` residual to the standard `5.5%` gate at `-0.5%` busy once `cache-hierarchy-bw-probe.md` replaced the flat `idealmemcontroller` placeholder with the explicit 5-tier GL1/GL2/MALL/DRAM hierarchy and silicon-measured `8`-set * `32`-way L0V), with 52 Study 4 2500 MHz clock-domain cross-check cases tracked in `amd/tests/deterministic/gfx1151/timing_gates/references/vmem_burst.json`.

All eight Phase 1 microkernel timing gates (`lds`, `wmma`, `load-use`, `issue-scale`, `wmma-hazard`, `vmem-burst`, `load-wmma`, `cache-hierarchy-bw`), unit/checkpoint/architecture tests, `golangci-lint` (`0` issues), and anchored Feather hardware-oracle matrices (`mm_fp16`, `scaled_mm`) pass under the single unified `-gpu gfx1151` configuration.

## Purpose

Prior probes (`load-use-delay-probe.md` and the initial depth-1 `load-wmma-dualwave-scheduler.md`) left RDNA 3.5 burst VMEM mechanics uncalibrated:
- Per-CU SQ->TA command/data bus bandwidth (`1` cy/load for SAddr, `2` cy/load for 64-bit VGPR-pair addresses, `5` cy/store for SAddr `global_store_b128`), per-SIMD 8-entry VMEM issue FIFO backpressure (`SQ_WAIT_INST_VMEM`), and per-CU 48-entry TA command queue + 8 KiB TA/TCP store data buffer (`SQ_VMEM_BUS_STALL`).
- Per-CU `128 B/cy` TD-to-VGPR return bus (`1/2/4` cycles for `b32`/`b64`/`b128`), per-CU `4` cache-lines/cycle L0V issue width (`b32_stride128` at `8.0` cy/load), and per-CU `32 B/cy` TCP-to-GL2 store write-through bus (`16.0` cy per `512 B` `st128`) plus `~250`-cycle global store commit `vscnt` latency.
- Per-wave 6-bit `vmcnt`/`vscnt = 63` Stage-1 ceiling (`SQ_WAIT_ANY`) vs Stage-2 SIMD VMEM FIFO saturation (`SQ_WAIT_INST_VMEM`), plus partial `s_waitcnt vmcnt(K)` pipelining (`K = 0..24`).
- Per-wave Stage-1 `VALU -> VMEM` (`VA_VDST = 16` cycles) and `VMEM -> VALU` (`VM_VSRC = 6 + BusCycles` cycles) interlocks, `s_clause` behavior, and burst VMEM overlapped with WMMA and VALU waves.
- 1500 MHz vs 2500 MHz SCLK clock-domain decomposition across L0V hits, warm-MALL latency, and warm-MALL `nowait` throughput.

## Location

- Probe kernels and hardware benchmark: `amd/tests/deterministic/gfx1151/vmem_burst_port_probe/hip/vmem_burst_port_probe.hip.cpp` and `amd/tests/deterministic/gfx1151/vmem_burst_port_probe/hip/build.sh`
- Simulator harness: `amd/tests/deterministic/gfx1151/vmem_burst_port_probe/main.go`
- Tracked gate assets: `amd/tests/deterministic/gfx1151/timing_gates/manifests/vmem_burst_models.json`, `amd/tests/deterministic/gfx1151/timing_gates/references/vmem_burst.json`, and `amd/tests/deterministic/gfx1151/timing_gates/compare_vmem_burst.py`
- Timing model and tests: `amd/timing/cu/rdna35vmem.go`, `amd/timing/cu/rdna35vmem_test.go`, `amd/timing/cu/checkpoint_test.go`, `amd/samples/sample/report.go`, and `amd/samples/runner/timingconfig/gfx1151/builder.go`

## Hardware mechanisms and primitive parameters

Silicon evidence combines 286 idle-GPU 1500 MHz PMC/timer cases (`APU_AVERAGE_GFXCLK = 1500 MHz`, `FCLK = 1729 MHz`, `UCLK = 1000 MHz`), 64 Study 4 2500 MHz cases (`GFXCLK = 2500 MHz`, `FCLK = 1743 MHz`, `UCLK = 1000 MHz`), and 16 decoded warm 1500 MHz ATT captures (`--att-target-cu 0 --grid-x 20` and `--grid-x 1`) plus a warm 1500 MHz ATT capture of `load_wmma_dualwave_scheduler` `load_only_m0f`.

| Primitive parameter | Silicon value | Hardware proof | Where configured |
|---|---:|---|---|
| Per-wave `vmcnt`/`vscnt` Stage-1 ceiling | `63` | `nowait_mall_0x01` ATT stalls load #64 in Stage 1 (`SQ_WAIT_ANY`, `SQ_WAIT_INST_VMEM = 0`). `b128_same_nowait_l0v_0xff` hits `SQ_WAIT_ANY = 1863` with `SQ_WAIT_INST_VMEM = 0.9` | `rdna35MaxVMemCnt = 63` in `rdna35vmem.go` |
| Per-SIMD VMEM issue FIFO depth | `8` | `st128_nowait_l0v_0x01` ATT issues stores `#1..#10` at `dt=1` while 2 drain at `5` cy each, then stalls `#11` by `5` cy (`SQ_WAIT_INST_VMEM`) | `rdna35VMemSIMDFIFODepth = 8` in `rdna35vmem.go` |
| SQ->TA command/data bus beats | `1` SAddr load, `2` 64-bit `vaddr` load, `1+dwords` store | ATT `dur = 1` (SAddr load), `dur = 2` (`v[5:6], off` load in `load_only_m0f` and `st128_nowait` epilogue), `dur = 5` (`st128`). `SQ_VMEM_BUS_ACTIVE` and `TA_FLAT_TOTAL_CYCLES` match 43/43 cases to `0.00` | `rdna35VMemBusSendCycles()` in `rdna35vmem.go` |
| Per-CU TA command queue depth | `48` | Jointly constrains `b128_nowait_l0v_0x33` (`SQ_WAIT_INST_VMEM = 831` vs `837`) and `ov_nowait_valu_l0v_m37` (`373` vs `359`) without triggering Stage-1 `vmcnt = 63` | `rdna35VMemTAQueueDepth = 48` in `rdna35vmem.go` |
| Per-CU L0V/TCP in-flight line slots | `320` (`256` ways + `64` miss/MSHR slots) | `b128_same_nowait_l0v_0xff` (`1` line/load, `252` lines/CU) stays below capacity (`Stage-1 vmcnt=63`), while `b128_nowait_l0v_0x33` (`4` lines/load) saturates L0V/TA (`Stage-2 SQ_WAIT_INST_VMEM = 837`) | `rdna35VMemL0VInFlightLines = 320` in `rdna35vmem.go` |
| Per-CU L0V cache geometry & bank latency | `32 KiB`, `8` sets * `32` ways strict LRU (GF(2) XOR), `4` lines/cy, `26` cy bank + `18` cy shared CU VGPR return tail (`44` cy total) | Refined from `8`-way to silicon-measured `8` sets * `32` ways in `cache-hierarchy-bw-probe.md` (cyclic `N = 257..264` steps `12.7%/25.6%/50.8%/100.0%`), eliminating victim-way locking on `nowait_mall_0x33` (`-0.5%` busy) while matching `b32_stride128_n8_l0v_0x01/0xff` (`8.0` cy/load = `32` lines / `4` lines/cy) | `WithL1VNumWays(32)`, `primitiveSetXORMasks(8, 63-7)`, `WithL1VBankLatency(26)`, `RDNA35VGPRReturnTailCycles = 18`, `VecMemTransPipelineWidth = 4` in `gfx1151/builder.go` |
| Per-CU TD-to-VGPR return bus | `128 B/cy` (`1/2/4` cy for `b32`/`b64`/`b128`) | `b1/b2/b4/b8/b16` L0V slope is exact `+4.0` cy/load (`107..167`). `b32/b64/b128` at `N=8` step `+1/+2/+4` cy/load (`109/117/135`). `b128_same_n8` matches `b128_n8` (`135.0` vs `135.0`, proving TD VGPR writeback-not cache lines-sets the `4` cy/load rate) | `VMemReturnBusFree` + `ReturnCycles` in `computeunit.go` |
| Per-CU TA/TCP store data buffer | `8192 B` (`16` `st128`) | `st128_contig_n8` (`<=16` stores/CU) has `SQ_VMEM_BUS_STALL = 0`. `st128_nowait` (`>16` stores) trips `SQ_VMEM_BUS_STALL > 0` (`112/224/448/896` scaling linearly with active stores) | `rdna35VMemStoreQueueBytes = 8192` in `rdna35vmem.go` |
| Per-CU TCP-to-GL2 store bus & commit `vscnt` tail | `32 B/cy` (`16` cy/`st128`), `VMemStoreAckLatency = 108` (with explicit GL1+GL2. Previously `175` on flat placeholder) | `st128_nowait` locks to `16.0` cy/store/CU (`256` on `0x01`/`0x05`, `512` on `0x03`, `1024` on `0x33`/`0xff`). `st128_contig_n8` measures `400.0` cy (L0V) / `402.0` cy (MALL), independent of L0V hit/miss | `rdna35VMemStoreBytesPerCycle = 32` in `rdna35vmem.go`, `VMemStoreAckLatency = 108` in `gfx1151/builder.go` |
| Per-wave `VALU <-> VMEM` Stage-1 interlocks | `VA_VDST = 16`, `VM_VSRC = 6 + BusCycles` | `ilock_valu_gld_l0v_0x01` ATT shows exact `dt = 16` (`v_add -> global_load_b128`) and `dt = 7` (`global_load_b128 -> v_add`), total `206.0` cy (`model = 205.0`, `-0.5%`). `st128` arms `VM_VSRC = 11` | `issuearbiter.go` and `scheduler.go` |
| Per-wave `s_getreg_b32` VMEM FIFO drain | Drains `RDNA35Waiting/SIMDFIFO/BusActive` | Reconciles `load-use` Study 1 (`global_load_b128 v[24:25], off -> s_getreg_b32 -> s_waitcnt` = `71.0` hw / `72.0` model) with `vmem-burst` `b1_l0v` (`global_load_b128 saddr -> s_waitcnt` = `75.1` hw / `74.0` model) | `waveVMEMFIFOReady()` in `rdna35vmem.go`, `issuearbiter.go`, `wavefrontstatetracker.go` |

### Prior timing-model and emulation bugs exposed and fixed

- Latent `Scoreboard.VCCFromVALU` carry-forwarding bug (`amd/timing/cu/scoreboard.go`): Warm 1500 MHz ATT of `load_wmma_dualwave_scheduler` `load_only_m0f` proved `v_add_co_u32 -> v_add_co_ci_u32_e64` issues at `dt = 1` cycle (`VALU -> VALU` carry forwarding), followed by `dt = 16` (`VA_VDST`) to `global_load_b128 v[5:8], v[5:6], off`. Previously, `SetVCCBusy(17)` blocked `v_add_co_ci_u32_e64` by a spurious `+16` cycles that masked the missing `+16`-cycle `VA_VDST` interlock on `ExeUnitVMem`. Tracking `VCCFromVALU` allows `hazardOnlyFromVALUVGPR` to bypass VALU-produced VCC on `VALU -> VALU` carry chains while preserving the 17-cycle `VALU -> SALU/Branch` stall (`AnyVCCBusy`) and `SALU -> VALU` VCC hazards.
- RDNA 3.5 `GLOBAL_*` `SAddr == 0` (`s[0:1]`) decoding/coalescing/ALU bug (`amd/insts/disassembler.go`, `amd/timing/cu/defaultcoalescer.go`, `amd/emu/gcn3/alu_flat.go`): RDNA 3.5 `GLOBAL_*` uses `SAddr = 124` (`NULL`) for OFF and `SAddr = 0` for valid scalar base pair `s[0:1]` (`Addr.RegCount == 1`). Fixing `SAddr == 0` handling while normalizing `SEG = FLAT` to `124`/`0x7f` and preserving legacy GCN3 `SAddr == 0` OFF when `Addr.RegCount == 2` resolved silent address corruption whenever the compiler allocated base pointers to `s[0:1]`.
- 4-way vs 8-way L0V set locking (`amd/samples/runner/timingconfig/gfx1151/builder.go`): Switching `WithL1VNumWays(4)` to RDNA 3.5's physical `WithL1VNumWays(8)` eliminated artificial 4-wave set-0 victim-way locking in Akita `writethroughcache` on `nowait_mall_0x33` while keeping `load-use` Study 1 `0x03 ring=64` spill (`6144` misses) intact.
- Counter observability (`VMemMetrics.*`) (`amd/samples/sample/report.go`): Added read-only per-WGP `VMemMetrics.{bus_active_cycles, bus_stall_cycles, ta_flat_cycles, return_bus_cycles, store_bus_cycles}` so the timing gate validates both wallclock/busy cycles and intermediate hardware bus/TA/wait/miss counters.

## Hardware and model results (1500 MHz tracked gate)

All 43 tracked cases run at repeats `[16, 32]` (86 simulations in `~5` seconds on 20 cores) via `./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes vmem-burst --jobs 20`. Representative summary across all four studies:

| Case | `SQ_BUSY` HW / Model (err) | `VMVS` HW / Model | `INST_VMEM` HW / Model | `BUS_ACT` HW / Model | `BUS_STALL` HW / Model | `GL2C_MISS` HW / Model |
|---|---:|---:|---:|---:|---:|---:|
| `s1a_b1_l0v_0x01` | 108.5 / 103.0 (-5.1%) | 75.1 / 74.0 | 0.0 / 0.0 | 1.0 / 1.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1a_b8_l0v_0x01` | 135.2 / 131.0 (-3.1%) | 96.4 / 95.0 | 0.0 / 0.0 | 8.0 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1a_b16_l0v_0x01` | 167.0 / 163.0 (-2.4%) | 121.0 / 119.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1a_b16_l0v_0x33` | 256.0 / 256.0 (-0.0%) | 840.0 / 848.0 | 0.0 / 0.0 | 64.0 / 64.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1a_b1_mall_0x01` | 384.5 / 398.0 (+3.5%) | 352.5 / 369.0 | 0.0 / 0.0 | 1.0 / 1.0 | 0.0 / 0.0 | 4.0 / 4.0 |
| `s1a_b16_mall_0x01` | 455.4 / 458.0 (+0.6%) | 408.4 / 414.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 64.0 / 64.0 |
| `s1b_b32_contig_n8_l0v_0x01` | 110.0 / 107.0 (-2.7%) | 70.0 / 71.0 | 0.0 / 0.0 | 8.0 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1b_b64_contig_n8_l0v_0x01` | 117.2 / 115.0 (-1.9%) | 78.0 / 79.0 | 0.0 / 0.0 | 8.0 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1b_b128_same_n8_l0v_0x01` | 135.2 / 131.0 (-3.1%) | 97.0 / 95.0 | 0.0 / 0.0 | 8.0 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1b_b32_stride128_n8_l0v_0x01` | 165.6 / 163.0 (-1.5%) | 127.0 / 127.0 | 0.0 / 0.0 | 8.0 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1b_b32_stride128_n8_l0v_0xff` | 256.0 / 256.0 (+0.0%) | 1736.0 / 1760.0 | 0.0 / 0.0 | 64.0 / 64.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1b_st128_contig_n8_l0v_0x01` | 400.0 / 399.0 (-0.2%) | 362.0 / 363.0 | 0.0 / 0.0 | 40.0 / 40.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s1b_st128_contig_n8_l0v_0xff` | 514.8 / 512.0 (-0.5%) | 3792.0 / 3808.0 | 0.0 / 0.0 | 320.0 / 320.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_pipe_k0_l0v_0x01` | 1292.1 / 1243.0 (-3.8%) | 1216.4 / 1184.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_pipe_k4_l0v_0x01` | 269.0 / 259.0 (-3.7%) | 195.0 / 200.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_pipe_k15_l0v_0x01` | 107.0 / 103.0 (-3.7%) | 45.0 / 44.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_pipe_k0_mall_0x01` | 5710.8 / 5963.0 (+4.4%) | 5638.7 / 5904.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 64.0 / 64.0 |
| `s2_b128_nowait_l0v_0x01` | 64.0 / 64.0 (+0.1%) | 0.0 / 0.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_b128_nowait_l0v_0x03` | 127.9 / 128.0 (+0.0%) | -0.1 / -0.2 | 0.0 / 0.0 | 32.0 / 32.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_b128_nowait_l0v_0x33` | 256.2 / 254.8 (-0.6%) | 0.6 / 0.0 | 837.0 / 831.0 | 64.0 / 64.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_b128_same_nowait_l0v_0xff` | 256.0 / 256.0 (-0.0%) | -0.6 / 8.9 | 0.9 / 1.0 | 128.0 / 128.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s2_st128_nowait_l0v_0x01` | 256.0 / 256.0 (+0.0%) | 0.0 / 0.0 | 212.0 / 213.0 | 80.0 / 80.0 | 112.0 / 176.0 | 0.0 / 0.0 |
| `s2_st128_nowait_l0v_0x03` | 512.0 / 512.0 (+0.0%) | 0.0 / 0.0 | 936.0 / 938.0 | 160.0 / 160.0 | 224.0 / 352.0 | 0.0 / 0.0 |
| `s2_b128_nowait_mall_0x01` | 96.9 / 99.8 (+3.0%) | 0.3 / 0.0 | 0.0 / 0.0 | 16.0 / 16.0 | 0.0 / 0.0 | 64.0 / 64.0 |
| `s2_b128_nowait_mall_0x03` | 154.9 / 161.5 (+4.3%) | -0.1 / -0.2 | 0.0 / 0.0 | 32.0 / 32.0 | 0.0 / 0.0 | 128.0 / 128.0 |
| `s2_b128_nowait_mall_0x33` | 325.1 / 340.9 (+4.9%)* | 5.8 / 5.4 | 1089.0 / 1187.1 | 64.0 / 64.0 | 0.0 / 0.0 | 256.0 / 256.0 |
| `s3_ilock_valu_gld_l0v_0x01` | 206.0 / 205.0 (-0.5%) | 0.0 / 0.0 | 0.0 / 0.0 | 8.0 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s3_ov_n4_wmma_l0v_m37` | 267.3 / 267.4 (+0.0%) | 424.8 / 420.7 | 0.0 / 0.1 | 20.0 / 20.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s3_ov_k4_wmma_l0v_m37` | 267.5 / 266.1 (-0.5%) | 440.2 / 457.9 | 0.5 / 0.0 | 40.0 / 40.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| `s3_ov_nowait_valu_l0v_m37` | 128.0 / 128.0 (+0.0%) | -1.0 / -4.2 | 358.6 / 373.2 | 40.0 / 40.0 | 0.0 / 0.0 | 0.0 / 0.0 |

Counter parity across all 43 cases: `SQ_INSTS_ALL`, `SQ_INSTS_FLAT`, `SQ_VMEM_BUS_ACTIVE`, `TA_FLAT_TOTAL_CYCLES`, and `GL2C_MISS` match hardware to `0.00` on 43/43 cases. `SQ_VMEM_BUS_STALL` matches `0.0` on all 40 non-store-saturated cases and scales `2x` on store-saturated `st128_nowait`.

## Study 4: 1500 MHz vs 2500 MHz SCLK clock-domain decomposition

Using `Cycles(f_sclk) = C_sclk + T_ns * f_GHz` across 52 matched cases at fixed `1500 MHz` (`FCLK = 1729 MHz`, `UCLK = 1000 MHz`) vs `2500 MHz` (`FCLK = 1743 MHz`, `UCLK = 1000 MHz`):

| Case | Timer 1500 MHz | Timer 2500 MHz | Ratio (2500/1500) | `C_sclk` est | Off-SCLK `T_ns` |
|---|---:|---:|---:|---:|---:|
| `s4_b1_l0v_0x01` | 106.79 | 106.91 | 1.0011 | 106.6 | 0.12 ns |
| `s4_b16_l0v_0x01` | 167.01 | 166.98 | 0.9998 | 167.1 | -0.03 ns |
| `s4_pipe_k0_l0v_0x01` | 1292.02 | 1291.84 | 0.9999 | 1292.3 | -0.18 ns |
| `s4_pipe_nowait_l0v_0x03` | 127.95 | 127.94 | 0.9999 | 128.0 | -0.02 ns |
| `s4_b1_mall_0x01` | 384.92 | 419.23 | 1.0891 | 333.4 | 34.31 ns |
| `s4_b16_mall_0x01` | 454.52 | 487.66 | 1.0729 | 404.8 | 33.14 ns |
| `s4_pipe_k0_mall_0x01` | 5710.06 | 6274.77 | 1.0989 | 4863.0 | 564.70 ns (`35.3` ns/load) |
| `s4_pipe_nowait_mall_0x01` | 97.70 | 106.69 | 1.0920 | 84.2 | 8.98 ns |
| `s4_pipe_nowait_mall_0x03` | 159.66 | 176.69 | 1.1067 | 134.1 | 17.03 ns |
| `s4_pipe_nowait_mall_0xff` | 323.51 | 358.36 | 1.1077 | 271.2 | 34.85 ns |

Every L0V-hit case is 100% SCLK-domain (`ratio = 0.988..1.002`, `T_ns ~ 0 ns`). Every warm-MALL case-including saturated `nowait_mall_0x03` and `nowait_mall_0xff`-scales uniformly by `+8.9%..+10.8%`, proving that the warm-MALL `nowait` ceiling (`5.0` cy/load/CU at 1500 MHz) is Little's Law on per-CU L0V in-flight line capacity divided by `L_miss` (`C_sclk ~ 304` cy + `~35` ns off-SCLK FCLK/MALL tail per load), not a fixed SCLK bandwidth cap. Explicit SCLK/FCLK/UCLK clock-domain separation remains deferred to `cache-hierarchy-bw-probe.md`.

## Remaining documented residuals and deferred items

- `s2_b128_nowait_mall_0x33` (closed in `cache-hierarchy-bw-probe.md`): Promoted to the standard `5.5%` gate (`-0.5%` busy, `0` residuals in `compare_vmem_burst.py`) once the explicit 5-tier GL1/GL2/MALL/DRAM hierarchy and silicon-measured `8`-set * `32`-way L0V replaced the flat `idealmemcontroller` placeholder.
- `SQ_VMEM_BUS_STALL` 4-cycle store-bus sub-counter offset (`112` vs `176` = `7` vs `11` cy/store on saturated `global_store_b128`): `cache-hierarchy-bw-probe.md` Study 3 sub-counter PMCs resolved this - `SQ_VMEM_BUS_STALL` is `100%` `SQ_VMEM_BUS_STALL_TA_ADDR_FIFO_FULL` (`112/224/896`), while `TCP_TCP_TA_REQ_STALL` equals `176/352/1408` (exact match to model `VMemMetrics.bus_stall_cycles`). Quantitatively bounded in `compare_vmem_burst.py` and `compare_load_wmma.py`.
- `s2_b32_nowait_l0v_0xff` / `s2_b64_nowait_l0v_0xff` Stage-1 vs Stage-2 split: Total cycles match to `-0.8%`/`-0.5%` (`127.1/128.1` and `127.5/128.1`) and combined wait within `-6.5%`/`-5.3%`, while the Stage-1 vs Stage-2 attribution split (`issue_wait_vmem` vs `stage1_wait`) is tracked diagnostically.
- Launch-phase bistability on `b8_l0v_0x33/0xff`: On hardware `--grid-x 1`, CU 0 waves lockstep-interleave to `163.0` cy while CU 1 waves in the same dispatch de-phase to `135.0` cy (`b8_l0v_0xff` ATT on CU 0 also de-phases to `135.0` cy. `s_clause 0x7` forces all 8 waves to `137.0` cy). Unconditionally saturated bursts (`b16_l0v_0x33 = 256.0`, `b32_stride128_n8_l0v_0xff = 256.0`) have no phase bistability and match `0.0%`.

## Reproduction commands

```bash
bash amd/tests/deterministic/gfx1151/vmem_burst_port_probe/hip/build.sh
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes vmem-burst --jobs 20
go test ./internal/architecture ./amd/insts/... ./amd/emu/gcn3/... ./amd/timing/cu/...
```
