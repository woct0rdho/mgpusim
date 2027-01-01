# Multi-WGP Cache Hierarchy, Coalescing, Store, and DRAM Bandwidth Probe Plan

## Status

Complete. All `79` gated cases across Studies 1-4 (including 2D tile reuse Study 2C, verified-warm `2500 MHz` MALL stores/copies, and Study 3B partial-line/strided stores) and all `9` structural/multi-clock invariants pass `compare_cache_hierarchy_bw.py` (`0` failures, `5` explicitly bounded store/copy/single-slice-ack residuals at `<= 14%`). All Phase 1 gates and anchored Feather matrices pass under the unified `-gpu gfx1151` configuration (see `amd/tests/deterministic/gfx1151/timing_gates/README.md`).

## Purpose

Prior Phase 1 probes calibrated single-WGP compute, scheduling, LDS, and burst VMEM against a flat post-L0V `idealmemcontroller` placeholder (`VMemStoreAckLatency = 175`, `idealmemcontroller.Latency = 238`, instantaneous `executeScratchInsts`, and zero-cycle `buffer_gl0_inv`). This probe characterizes and models the full multi-WGP, multi-clock Radeon 8060S (`gfx1151`, RDNA 3.5) memory hierarchy:
- Explicit 5-tier topology across 4 physical Shader Arrays (`2 SE * 2 SA * 5 WGPs = 20 WGPs = 40 physical CUs`): per-CU `32 KiB` L0V (`8` sets * `32` ways strict LRU, GF(2) XOR indexing) -> per-CU `128 B/cy` `L0VLink` -> `4 * 256 KiB` per-SA `GL1` (`4` banks * `64 KiB`, `256 B` bank interleave, `512 B/SCLK-cy` per SA) -> per-SA `256 B/cy` read / `128 B/cy` write `GL2Link` -> `8 * 256 KiB = 2 MiB` `GL2` (`256 B` slice interleave, `128 B/cy` read / `64 B/cy` write per slice) -> `8 * 4 MiB = 32 MiB` write-back `MALL` (`64 B` lines, `2133 MHz` FCLK domain) -> `8` `LPDDR5X-8000` DRAM channels (`64 B` lines, `460 MHz` effective channel clock).
- Multi-clock algebraic separation between SCLK-domain tiers (`L0V`, `L0S`, `GL1`, `GL2`), FCLK-domain `MALL` (`2133 MHz` sustained / `~1600 MHz` low-traffic DPM), and fixed-rate `LPDDR5X-8000` DRAM (`235 GB/s` ceiling, independent of SCLK).
- Cache-coherency modifiers (`GLC` bypassing `L0V`+`GL1` to `GL2`, `DLC`/`SLC` non-temporal LRU insertion in `GL2`/`MALL` with `GL1` no-allocate), explicit `buffer_gl0_inv` L0V control invalidation handshake, scalar `L0S` (`16 KiB`, `4`-way, GF(2) XOR) and `SALU <-> SMEM` pipeline timing, global store throughput / `s_waitcnt_vscnt(K)` hiding / `SQ_VMEM_BUS_STALL` sub-counters, cached dword-interleaved `scratch_*` spills (`SVE=0` zero-address-beat bus accounting), and 128 B coalescing/misalignment/stride-128 fill serialization.

## Location

- Probe kernels and hardware benchmark: `amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/hip/cache_hierarchy_bw_probe.hip.cpp` and `amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/hip/build.sh`
- Simulator harness: `amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/main.go`
- Tracked gate assets: `amd/tests/deterministic/gfx1151/timing_gates/manifests/cache_hierarchy_bw_models.json`, `amd/tests/deterministic/gfx1151/timing_gates/references/cache_hierarchy_bw.json`, and `amd/tests/deterministic/gfx1151/timing_gates/compare_cache_hierarchy_bw.py`
- Timing model, platform, and tests: `amd/samples/runner/timingconfig/gfx1151/builder.go`, `amd/samples/runner/timingconfig/gfx1151/builder_test.go`, `amd/samples/runner/timingconfig/shaderarray/builder.go`, `amd/samples/runner/platform.go`, `amd/timing/wnacache/`, `amd/timing/lineadapter/`, `amd/timing/fairconn/`, `amd/timing/cu/rdna35vmem.go`, `amd/timing/cu/rdna35vmem_test.go`, `amd/timing/cu/scoreboard.go`, `amd/timing/cu/scheduler.go`, `amd/timing/cu/computeunit.go`, `amd/timing/cu/issuearbiter.go`, `amd/timing/cu/state.go`, `amd/timing/cu/defaultcoalescer.go`, `amd/insts/disassembler.go`, `amd/emu/gcn3/alusopk.go`

## Silicon hardware characterization and primitive parameters

All baselines were captured on a verified-idle Radeon 8060S (`gfx1151`) at fixed `1500 MHz` and `2500 MHz` SCLK via `gpu_clock.sh`, supplemented by targeted idle-GPU micro-experiments for L0V set/way/replacement/MSHR (`probe_l0v_repl`, `probe_l0v_mshr`, cyclic `N = 256..384`), L0S/SMEM hazards (`probe_smem_hazard`, `probe_smem_hazard2`), and `rocprofv3` PMCs (`TCP_*`, `GL1C_*`, `GL2C_*`, `SQ_VMEM_BUS_STALL_*`, `TCP_TCP_TA_REQ_STALL`).

| Primitive parameter | Silicon value | Hardware proof | Where configured |
|---|---:|---|---|
| Physical topology & HWS WGP placement | `2 SE * 2 SA = 4` SAs, `5` WGPs/SA (`20` WGPs, `40` CUs) | `HW_ID1` sweep across `grid-x = 1..20`: alternates `SE0/SE1` on `SA0` first (`g1 -> 1` SA, `g2..g10 -> 2` SAs with `3+2` split at `g5`, `g20 -> 4` SAs) | `numPhysShaderArrays = 4`, `se = i%2`, `saIdx = (i/10)%2`, `wgp = (i/2)%5` in `gfx1151/builder.go` |
| Per-CU L0V cache geometry & policy | `32 KiB`, `8` sets * `32` ways, strict LRU, GF(2) XOR, cross-wave MSHR coalescing | Cyclic `N = 256..264` stride-128 B pointer chase steps `0.0% / 12.7% (33/257) / 25.6% (66/258) / 50.8% (132/260) / 100.0%`. `probe_l0v_repl` proves single re-touch promotes LRU way. `probe_l0v_mshr` proves `64` TCP reads -> `32` `GL1C_REQ`. Power-of-2 strides `4..256 KiB` fit all 256 lines | `l0vNumWays = 32`, `primitiveSetXORMasks(8, 63-7)`, `WritePolicyWriteEvict` in `gfx1151/builder.go` |
| Per-CU L0V -> GL1 fill link | `128 B/SCLK-cy` per CU (`256 B/cy` per WGP) | `4a_b32_s128_l0v` (`399.0` cy) and `4a_b32_s128_gl2` (`502.0` cy) serialize 256 uncoalesced misses at `1` line/cy. `2a_gl1_g1` runs `257.3` cy/grp | `SA[i].L0VLink[0..1]` (`Width=1`, `128 B`) in `gfx1151/builder.go` |
| Per-SA GL1 cache & banking | `256 KiB/SA` (`4` banks * `64 KiB`), `256 B` bank interleave (`addr[9:8]`), `512 B/SCLK-cy/SA`, `40`-cy bank | Pointer-chase cliff `32 KiB -> 122.9` cy (`+47.0` cy over L0V) up to `256 KiB`. SCLK-invariant (`122.9` at 1500 & 2500 MHz). `GL1C_REQ / 4` matches `g20` `GL1C_BUSY`. `256 B..4 KiB` stride matrix confirms GF(2) XOR sets | `gl1BankLatency = 40`, `gl1BanksPerSA = 4`, `gl1BankInterleaveB = 256`, `DiscardNonTemporalFills = true` |
| Per-SA GL1 -> GL2 link & GLC bypass | `256 B/cy` read, `2 * 64 B` dirty-sector write (`128 B/cy`), `37`-cy crossbar. `GLC` bypass `80` cy | `g1..g20` GL2 scaling saturates `256 B/cy/SA` (`1024 B/cy` across 4 SAs). `3b_part32_16L_g20_gl2` (`2679.5` cy) proves 32 B partial writes consume one 64 B sector beat. `1b_glc_8k/128k` = `217.25` cy (`GL1C_REQ = 0`, `GL2C_HIT = 100%`) | `gl1LinkLatency = 37`, `Width = 2`, `WriteWidth = 2`, `WriteSectorBytes = 64`, `glcBypassLatency = 80` in `gfx1151/builder.go` |
| GL2 cache & subline write-allocate | `2 MiB` (`8 * 256 KiB`), `256 B` slice interleave (`addr[10:8]`), `128 B/cy` read / `64 B/cy` dirty-sector write per slice, `50`-cy bank, byte-valid subline write-allocate (zero RFO) | `2b_gl2_s128..s2048` shows exact `2x` conflict cliff above `256 B`. Bare-metal `GL2C` PMCs on `3b_part32_16L_g20_gl2` (`GL2C_HIT=20480`, `GL2C_MISS=0`, `GL2C_MC_RDREQ=0`, `GL2C_MC_WRREQ=0`) and `g20_mall` (`GL2C_MC_RDREQ=0`, `GL2C_EA_WRREQ_64B=0`) prove zero-RFO subline write-allocate and dirty-sector-only eviction | `wnacache` (`SublineWriteAllocate = true`, `InsertNonTemporalAtLRU = true`), `gl2BankLatency = 50`, `L2Input` (`WriteBeatBytes = 64`) |
| Memory-side MALL (FCLK domain) | `32 MiB` (`8 * 4 MiB`), `64 B` lines, `2133 MHz` FCLK (`1092 GB/s`), `65` SCLK-cy GL2->GCEA + `75` FCLK-cy fabric + `12` FCLK-cy bank, `WriteHeaderCycles = 1`, subline write-allocate | Two-point SCLK decomposition `346.6` vs `390.0` cy (`281.5` SCLK cy + `43.4 ns`). Warm `2485-2491 MHz` `3a_st128_nw_mall_g20_2500` (`4475.25` cy, `732 GB/s`) and `3a_copy_mall_g20_2500` (`3078.87` cy) verify `WriteHeaderCycles = 1` (`728 GB/s`) and independent full-duplex R/W channels | `defaultMALLFreq = 2133 MHz`, `mallInterfaceLatency = 65`, `mallFabricLatency = 75`, `mallBankLatency = 12`, `WriteHeaderCycles = 1`, `SkipCleanWriteFragments = true` |
| LPDDR5X-8000 DRAM (off-SCLK) | `8` channels * `64 B` @ `460 MHz` (`235.5 GB/s`), `43`-cycle pipeline depth | `515.6` cy @ 1500 MHz vs `658.3` cy @ 2500 MHz (`142.7 ns` off-SCLK DRAM tail). `g20` linear streaming saturates at `235-236 GB/s` independent of SCLK | `defaultDRAMFreq = 460 MHz`, `dramPipelineDepth = 43` in `gfx1151/builder.go` |
| Scalar L0S & `SALU <-> SMEM` pipeline | `16 KiB` `4`-way GF(2) XOR, `9`-cy L0S->GL1 miss link. `+8` cy structural `SALU(SGPR)->SMEM`, `+9` cy SGPR-dep `SALU->SMEM`, `+2` cy `SMEM->SALU`, `4`-wide `ScalarMem` return drain | `probe_smem_hazard2` measures `28.0` cy pure `s_load` hit, `38.5` cy indep SALU->SMEM, `39.5` cy dep SALU->SMEM, `43.62` cy `1c_l0s_8k` chase. `1c_l0s_{8k,128k,1m,4m}` = `43.6 / 100.6 / 194.0 / 323.9` cy | `l0sMissLinkLatency = 9`, `MarkSALUSMEMHazard`, `MarkSMEMReturnBusy`, `processInputFromScalarMem` |
| `buffer_gl0_inv` control handshake | `2.31` cy/inv standalone. Full L0V invalidation -> GL1 refill (`124.88` cy/hop) | `1d_gl0_inv_standalone` = `2.312` cy/inv. `1d_gl0_inv_pchase_8k` = `124.875` cy/hop (`100%` GL1 hits) | `evalBufferGL0Inv`, `L1VControl[0..1]` (`CmdPause`/`CmdInvalidate`/`CmdEnable`) |
| Global stores, partial sectors, & `scratch_*` | `VMemStoreAckLatency = 108`. `64 B` dirty-sector store cadence (`2 cy/sector`, `32 B/cy`), `waveHasPendingBusWAR`, cached dword-interleaved `scratch_*` (`SVE=0` = `0` addr beats) | `st128_vscnt(0/2/4/8/nw)` = `255.2 / 85.0 / 51.1 / 28.6 / 16.0` cy. `3b_{full64_8L,part32_16L,stride128_32L}` = `17.6 / 32.0 / 64.1` cy (`1:2:4` sector scaling). `scr_lat_{ld,st}32` = `75.6 / 232.9` cy (`bus=0/8`) | `VMemStoreAckLatency = 108`, `rdna35AnnotateStoreAccesses`, `waveHasPendingBusWAR`, `ScratchBase` |
| Fair per-destination xbars & SQG LFSR | Round-robin per-destination xbars (`fairconn`). Distinct per-`(SE, SA, WGP)` SQG seed (`WGP 0 = 0x9e3779b9`) | Eliminates static port-order bias across `10:4` SA->GL1 and `4:8` GL1->GL2 fan-in plus 20-WGP lockstep phase cloning on `2a_gl1_g20` (`l0m = 7111` vs HW `7130-7710`) | `amd/timing/fairconn/`, `rdna35WGPLFSRSeed()` in `issuearbiter.go` and `state.go` |

### Prior timing-model and emulation bugs exposed and fixed

- L0S `SetMappingHash` conflict misses & missing `SALU <-> SMEM` pipeline (`shaderarray/builder.go`, `gfx1151/builder.go`, `scoreboard.go`, `scheduler.go`, `computeunit.go`): `L1SCache` lacked `SetIndexing`, suffering 5 bogus conflict misses per 8 KiB wrap in `smem_latency`/`smem_burst4`/`1c_l0s_8k`, while `Scoreboard.hasHazard` treated SMEM load destination `inst.Data` as a source operand and `processInputFromScalarMem` drained only 1 response/cycle on a 4-SIMD WGP. Configuring 32-set GF(2) XOR indexing, adding `isSMEMLoad`, `SALU(SGPR) -> SMEM` (`+8`/`+9` cy) and `SMEM -> SALU` (`+2` cy) hazards, and draining up to `ScalarUnitCount` responses per cycle closed both `1c_l0s_*` (`-0.0%..-0.3%/+0.7%/+2.5%`) and `issue-scale` `smem_burst4-0x0f/0xff` (`-1.89%/-2.68%`).
- RDNA 3.5 `DLC` decoding, `s_cmpk_*` ALU, and `instReadsSCC` (`amd/insts/disassembler.go`, `amd/emu/gcn3/alusopk.go`, `amd/timing/cu/scoreboard.go`): Fixed RDNA 3.5 `FLAT` `DLC` bit (`bit 13`), added missing `s_cmpk_*` signed/unsigned ALU ops, and marked `s_addc_u32`/`s_subb_u32`/`s_cselect_b64` as SCC readers.
- Per-slot `ScratchBase` allocation & cached `scratch_*` execution (`amd/timing/cu/rdna35vmem.go`, `defaultcoalescer.go`, `computeunit.go`): Routed `scratch_load_*` / `scratch_store_*` with `ScratchBase != 0` through the real L0V/GL1/GL2/MALL hierarchy with dword-interleaved 128 B coalescing and `SVE=0` zero-address-beat bus accounting.
- Closed `vmem-burst` `s2_b128_nowait_mall_0x33` residual: With the real 5-tier hierarchy and silicon-measured `8`-set * `32`-way L0V, `s2_b128_nowait_mall_0x33` improved from `+4.9%/+5.7%` to `-0.5%` busy (`323.6` vs `325.1`), promoting `vmem-burst` to `0` residuals (`43/43` strict PASS).
- `SQ_VMEM_BUS_STALL` sub-counter resolution (`hw_part3_pmc.json`): Hardware PMCs proved `SQ_VMEM_BUS_STALL` on saturated `global_store_b128` is 100% `SQ_VMEM_BUS_STALL_TA_ADDR_FIFO_FULL` (`112 / 224 / 896`), while `TCP_TCP_TA_REQ_STALL` equals `176 / 352 / 1408` - matching our model's `VMemMetrics.bus_stall_cycles` (`176 / 352`) to `0.00` (`4` cycles/store are hidden in the TA->TCP handshake).

## Hardware and model results (tracked gate)

All `79` tracked cases and `9` invariants run via `./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes cache-hierarchy-bw --jobs 32`. Highlights across Studies 1-4:

| Study / Case | HW | Model | Error | Counter / Tier verification |
|---|---:|---:|---:|---|
| `1a_l0v_8k_1500` / `2500` | 75.88 / 75.88 | 75.60 / 75.60 | -0.4% / -0.4% | L0V hits `>= 200`, SCLK-invariant |
| `1a_gl1_128k_1500` / `2500` | 122.88 / 122.88 | 123.60 / 123.60 | +0.6% / +0.6% | GL1 hits `>= 200`, SCLK-invariant |
| `1a_gl2_1m_1500` / `2500` | 217.24 / 217.24 | 217.60 / 217.60 | +0.2% / +0.2% | GL2 hits `>= 200`, SCLK-invariant |
| `1a_mall_4m_1500` / `fclk1600` / `2500` | 346.56 / 370.60 / 389.96 | 357.96 / 380.14 / 402.33 | +3.3% / +2.6% / +3.2% | Off-SCLK FCLK scaling & DPM delta |
| `1a_dram_36m_1500` / `2500` | 515.55 / 658.29 | 512.46 / 657.84 | -0.6% / -0.1% | Off-SCLK LPDDR5X scaling (`1.284x`) |
| `1a_l0v_s4k_n256` / `s64k_n256` | 75.88 / 75.88 | 75.60 / 75.60 | -0.4% / -0.4% | Conflict-free GF(2) XOR L0V |
| `1b_glc_8k` / `128k` / `4m` / `gsd_8k` | 217.25 / 217.25 / 347.19 / 217.25 | 216.60 / 216.60 / 356.97 / 216.60 | -0.3%..+2.8% | `L0=0`, `GL1=0`, `GL2>=200` |
| `1c_l0s_8k` / `128k` / `1m` / `4m` | 43.62 / 100.62 / 194.01 / 323.90 | 43.61 / 100.35 / 194.35 / 333.91 | -0.3%..+3.1% | Full scalar L0S->GL1->GL2->MALL ladder |
| `1d_gl0_inv_standalone` / `pchase_8k` | 2.31 / 124.88 | 2.31 / 124.60 | +0.0% / -0.2% | Post-inv GL1 refill (`>= 200` GL1 hits) |
| `2a_l0v_g1` / `g20` | 255.85 / 255.32 | 256.00 / 258.00 | +0.1% / +1.0% | Linear 20-WGP L0V scaling |
| `2a_gl1_g1` / `g5` / `g20` | 257.31 / 262.42 / 419.61 | 247.46 / 261.69 / 406.45 | -3.8% / -0.3% / -3.1% | `gl1_miss = 0`, `g20 l0m = 7111` (HW `7130-7710`) |
| `2a_gl2_g1/2/4/5/10/20` (1500) & `g20` (2500) | 272 / 274 / 511 / 662 / 1272 / 1283 / 1283 | 297 / 271 / 536 / 666 / 1263 / 1307 / 1286 | -1.2%..+9.1% | `l2h = 10240`, `l2m = 0` |
| `2a_mall_g20_1500` / `2500` | 2537.35 / 3037.97 | 2560.00 / 2995.00 | +0.9% / -1.4% | `l2m = 10240`, off-SCLK ratio `1.170x` |
| `2b_gl2_s128..s2048` | 315 / 318 / 638 / 1257 / 2501 | 322 / 321 / 638 / 1276 / 2560 | -0.0%..+2.3% | Exact 2x slice-conflict cliff `> 256 B` |
| `2c_reuse_1x1` / `4x4` (`8x16 k=8`) | 17418.8 / 13662.2 | 16163.3 / 13340.2 | -7.2% / -2.4% | 2D swizzle `-17.5%` speedup & GL2 traffic drop |
| `3a_st128_vscnt{0,2,4,8,nw}` | 255.2 / 85.0 / 51.1 / 28.6 / 16.0 | 253.8 / 84.6 / 50.9 / 28.3 / 16.0 | -1.1%..+0.0% | `bus = 80.0` exact |
| `3a_st128_nw_mall_g20_2500` / `copy_mall_2500` | 4475.3 / 3078.9 | 4494.3 / 2970.8 | +0.4% / -3.5% | Verified warm `2485-2491 MHz`, `WriteHeaderCycles = 1` |
| `3b_{full64_8L,part32_16L,stride128_32L}_g1` | 17.62 / 32.00 / 64.06 | 16.75 / 32.00 / 64.00 | -5.0%..+0.0% | Exact `1:2:4` 64 B sector scaling, `l2m=0`, `dr=0` |
| `3b_part32_16L_g20_gl2` | 2679.50 | 2681.50 | +0.1% | Exact `l2wh=20480`, `l2m=0`, `dr=0`, `dw=0` (zero RFO) |
| `3c_scr_lat_{ld,st}32` & `scr_{l0v,gl1,bw}_b128` | 75.6 / 232.9 / 16.0 / 10.1 / 40.7 | 75.6 / 238.6 / 15.6 / 9.8 / 39.6 | -2.7%..+2.5% | `SVE=0 bus = 0/8/0/0/32` exact |
| `4a_b128/b32/u16/sload` (L0V & GL2) | 214..502 | 199..491 | -6.9%..+6.4% | Exact `l0r = 32/40/8`, `l0m = 256/32/8`, `gl1h/l2h = 256` |

## Remaining documented residuals and deferred items

- Five explicitly bounded store/copy/single-slice-ack residuals (`<= 14%` in `STORE_SAT_RESIDUALS` in `compare_cache_hierarchy_bw.py`, avoiding non-power-of-two bus widths or uncalibrated R/W turnaround fits):
  - `3a_st128_nw_gl2_g20_mff` (`hw = 2930.6`, `md = 2596.2`, `-11.4%`, `l2wh = 10240`): silicon sustains `671 GB/s` (`87.3%` of `512 B/cy` GL2 write port) vs `~99%` in the ideal `lineadapter`.
  - `3a_copy_gl2_g1_mff` (`hw = 586.5`, `md = 519.0`, `-11.5%`): single-WGP mixed load+store adds `~74` cy TCP R/W turnaround above the `512`-cy `32 B/cy` store floor.
  - `3a_copy_mall_g20_mff` (`hw = 2180.4`, `md = 1917.8`, `-12.0%`): at `1500 MHz` SCLK, silicon mixed copy sustains `~88%` of the `512 B/SCLK-cy` GL2<->GCEA write port (`2500 MHz` matches `-3.5%`).
  - `3b_part32_16L_lat_mall` & `3b_part32_16L_lat_dram` (`hw = 326.2`, `md = 287.5`, `-11.9%`, `l2m = 0`, `dr = 0`): `16` partial lines serialized on 1 GL2 slice add `~39` cy TCP->GL2 ack serialization. Both MALL and DRAM are equal (zero RFO).
- Single-bit `memprotocol.ReadReq.NonTemporal` in Akita v5: `GL1` discards non-temporal fills and `GL2`/`MALL` insert at LRU. Separating independent `DLC` vs `SLC` per-tier eviction bits would require an upstream Akita protocol extension.
- `L0I` `fp65536-0xff` next-line prefetch remains tracked in `issue-scale-probe.md`.
- 4 KiB vector TLB walks: Study 4 confirmed `2 MiB` hugepage TLB coverage up to `256` entries (`512 MiB` before walking). `log2PageSize = 21` remains the gfx1151 default matching ROCm allocations.

## Reproduction commands

```bash
bash amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/hip/build.sh
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --jobs 32
go build ./... && golangci-lint run ./... --timeout=10m
go test -count=1 ./internal/architecture ./amd/insts/... ./amd/emu/gcn3/... \
  ./amd/timing/cu/... ./amd/timing/lineadapter/... ./amd/timing/wnacache/... \
  ./amd/timing/fairconn/... ./amd/samples/runner/timingconfig/gfx1151/...
./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored
```
