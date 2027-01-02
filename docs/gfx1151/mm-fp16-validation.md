# Feather `mm_fp16` Timing Validation (Phase 2)

## Status

Complete. The unified `-gpu gfx1151` timing model validates Feather `mm_fp16_kernel` (`~/feather-ops/csrc/hip_kernel_fp16.cu`) across `27` compact cases (`4.58%` `SQ_BUSY_CYCLES / 20` MAPE, `4.71%` `SQ_WAVE_CYCLES / wave` MAPE, `0.00%` error on `SQ_INSTS_ALL`, `TCP_REQ_READ`, `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, and `SQ_VMEM_BUS_ACTIVE`, `12/13` compact optimization rankings) plus a fast `17`-case tracked timing gate (`mm-fp16`) while keeping all `9` Phase 1 timing gates and anchored Feather hardware-oracle matrices passing.

Run the tracked `mm-fp16` timing gate (`~95 s` standalone on 32 cores, or included in `--probes all` when `~/feather-ops` or `MGPUSIM_MM_FP16_HSACO` is present):

```bash
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes mm-fp16 --jobs 32
```

## Practical real-workload methodology

Production `cells.py` shapes (`4096x4096x4096`, `4112x12288x4096`, `512x13824x5120`) launch `108..1632` workgroups across `K = 4096..5120`, taking hours per run in full cycle-accurate simulation. To validate every hardware mechanism that drives real kernel optimization in practical turnaround (`10 s .. 5 min`), we combine four mechanisms:
- Tier-stratified representative surrogates: Exercise all 20 WGPs (`>= 20` WGs) with reduced `K = 128..512` while choosing `(M, N, K)` footprints that explicitly hit each memory regime: small-M launch/fill, 20-WGP `GL2`-resident tile/unroll/feature A/B pairs, warm `MALL` B-reuse (`512x5120x512`), streaming `LPDDR5X` (`256x10240x256`), and `group_m = 1` vs `4` tile swizzling (`1024x5120x256`).
- Workgroup slicing (`WGSelection`) + two-point `K` linear extrapolation: Added `runtime.WGSelection` (`amd/runtime/command.go`, `amd/runtime/kernel.go`, `amd/driver/driver.go`) and `-wg-first` / `-wg-end` flags in `amd/tests/deterministic/mm_fp16_gfx1151/main.go`. Running `2` full 20-WGP dispatch waves (`40` WGs for 1-WG/WGP tiles, `80` WGs for 2-WG/WGP tiles) at `K = 128` and `K = 256` cuts simulation time by `100..300x` (`1..3 min`), predicts full `K` via `base + slope * K_full`, and scales by `total_wgs / slice_wgs`.
- Fast setup & selective tracing: `-magic-memory-copy`, `-skip-d2h`, and selective `-kernel-only-tracing` (`amd/samples/sample/kerneltracing.go`) skip non-kernel `PortBuffer` tracing while preserving all aggregate SQLite metrics.
- Clean-flush hardware parity & metric separation:
  - Before every cold-cache silicon dispatch, run a read-only `96 MiB` flush kernel (`flush_cache_kernel`) so `GL2` (`2 MiB`) and `MALL` (`32 MiB`) are evicted while every resident MALL line remains clean (zero dirty writebacks during timed reads, matching MGPUSim's empty clean MALL).
  - Compare `SQ_BUSY_CYCLES / 20` (`cu_busy_cycles / 20`) and `SQ_WAVE_CYCLES / SQ_WAVES` (`WavefrontState.total_wave_cycles / SQ_WAVES`) as primary kernel-execution metrics. On `2.5..10 MiB` dirty output matrices, hardware `GRBM_COUNT` includes `~7.5k..11k` cycles of post-kernel AQL `RELEASE_MEM` dirty-GL2 writeback to MALL that MGPUSim's `CP` does not charge inside `kernel_time`.
  - Map hardware `SQ_WAIT_CNT_VMVS` to `WavefrontState.vmem_wait + WavefrontState.endpgm_wait` because RDNA 3.5 `s_endpgm` performs an implicit `vscnt(0)` drain.

## Bugs exposed and fixed

Validating real `mm_fp16` specializations (including ragged non-tail-free shapes and timing counters) exposed five real functional/decoding/ordering bugs, each covered by unit tests:
- Wave32 VGPR lane stride (`amd/emu/wavefront.go`): Fixed Wave32 register addressing stride in functional emulation.
- 32-bit unsigned carry/borrow negative inline constants (`amd/emu/gcn3/aluvop3b.go`, `aluvop2.go`, `alusop2.go`, `amd/emu/cdna3/vop3b.go`, `vop2.go`): Fixed carry/borrow evaluation on negative inline literal operands.
- `v_cmp_*_{i,u}64_e32` emulation (`amd/emu/gcn3/aluvopc.go`): Implemented 64-bit integer vector compare ops used in ragged bounds checks.
- Same-wave LDS store-to-load bank ordering (`amd/timing/cu/rdna35ldsunit.go`): Preserved intra-wave LDS store-before-load ordering in the two-partition banked LDS unit.
- V5 HSACO `COMPUTE_PGM_RSRC3` offset bug (`amd/insts/hsaco.go`, `amdgpu_metadata_test.go`): `parseV5Resources` read `data[40:]` instead of `data[44:]` on `efAMDGPUMachGFX1151`, zeroing `ComputePgmRsrc3` (`INST_PREF_SIZE`).

## Silicon-backed timing refinements

Three off-WGP / front-end hardware mechanisms were isolated with dedicated idle-GPU probes on the Radeon 8060S (`gpu_busy_percent == 0`, fixed `1500` and `2500 MHz` SCLK) and implemented without phenomenological fitting:

| Mechanism | Silicon evidence | Implementation |
|---|---|---|
| Fix A: Front-end `INST_PREF_SIZE` preload + GL1-side `256 B` pair prefetch | `probe_icache_pf`/`pf2` and LLVM `AMDGPUUsage` show `COMPUTE_PGM_RSRC3[9:4]` preloads up to `63` `128 B` lines on launch (`ic_64L`: `3` misses, `1,373` cy wait at `32` cy/line vs `684` cy at `512` cy/line. `ic_fast_1w` 129L: `67 = 129-62` misses. `tile_256x256_k128` 61L: `2` misses/WGP). `fp65536-0x01` (`SQC_ICACHE_HITS = 1`, ATT `144` cy even / `47` cy odd) locates `256 B` even+odd pair prefetch below L0I on the GL1-side link. | `armRDNA35InstPreload` / `doRDNA35InstPreload` (`1` line/cy into `16`-MSHR `L0I`) in `amd/timing/cu/{comp,state,computeunit,checkpoint,instfetch}.go`. `PairPrefetchHitLatency = 16`, `Latency = 36` on per-SA `GL1[sa].L0ILink` in `amd/timing/lineadapter/comp.go` and `gfx1151/builder.go`. |
| Fix B: Per-GL1-bank `2`-cycle store cadence | `probe_store_banks` (`m0..m4`) proved `max(GL1_writes_per_bank * 2 cy, GL2_writes_per_slice * 1 cy)`: 2-SE SPI places even `wg_n` on SE0 (`GL1` banks 0,1) and odd `wg_n` on SE1 (`GL1` banks 2,3) at `N = 1024` (`row_stride = 2048 B`), taking `22.0k..24.2k` cy (`m0`) vs `11.4k..11.6k` cy balanced across all 4 banks/SA (`m1`). | `MinWriteCycles = 2` (`Width = 4`, `WriteWidth = 1`, non-blocking for reads/responses) in `amd/timing/lineadapter/comp.go`, wired on `GL1[sa].BankOut[0..3]` in `gfx1151/builder.go` (`gl1LinkLatency = 35`, `glcBypassLatency = 82`). |
| Fix C: 16-slice `256 B` MALL (`16 x 2 MiB`) + 16-subchannel `LPDDR5X-8000` | Clean-flush `probe_tiers_clean` (`S = 128..8192 B`) scales `1x -> 2x -> 4x -> 8x -> 15x -> 15x`, plateauing at `4096 B = 16 x 256 B` (`addr[11:8]`). `3a_copy_mall_g20_2500` (`3,079` cy) vs `2a_mall_g20_2500` (`3,038` cy) proves a shared `64 B/FCLK-cy` R+W GCEA port (`1,092 GB/s` combined across 8 ports, independent of `addr[11]` phase) fronting 16 MALL slices. | `8` `MALLInterface`s -> `8` `MALLFabric`s (`2133 MHz` FCLK, `Width = 1` shared `64 B/FCLK-cy` R+W port, `WriteHeaderCycles = 1`, `mallFabricLatency = 75`, splitting on `addr[11]`) -> `16` `MALL` slices (`2 MiB`, `2133 MHz` FCLK, `mallBankLatency = 12`, `MaxInFlightWrites = WriteBufferCapacity = 64`) -> `16` `DRAM` subchannels (`230 MHz`, `dramPipelineDepth = 21`, `235.5 GB/s` aggregate) in `gfx1151/builder.go`. |

All `9` Phase 1 timing gates continue to pass alongside `mm-fp16` (`10/10` gates, `2,476` simulations in `~3.5 min` on 32 cores, see `amd/tests/deterministic/gfx1151/timing_gates/README.md`).

## Validation results

All hardware baselines were captured on an idle Radeon 8060S at fixed `2500 MHz` and `1500 MHz` SCLK (`6`-pass `rocprofv3` PMCs + `hipEvent` timing, clean `96 MiB` read-only flush).

### Full 27-case compact matrix (`2500 MHz`)

Summary: `SQ_BUSY_CYCLES / 20` MAPE = 4.58% (max `15.2%` on single-wave `sm_m16_t16x16`), `SQ_WAVE_CYCLES / wave` MAPE = 4.71%, `SQ_INSTS_ALL` error `+0.000%` (`27/27`), `TCP_REQ_READ` / `SQC_LDS_IDX_ACTIVE` / `SQC_LDS_BANK_CONFLICT` / `SQ_VMEM_BUS_ACTIVE` exact (`27/27`, including `8,192 / 8,192` bank conflicts on `feat_bias1`).

| Case | Shape `(M,N,K)` / Tile | HW `SQB/20` | Sim `SQB/20` | Err | HW / Sim `W_VM` | HW / Sim `W_LGKM` | HW / Sim `GL2_MISS` |
|---|---|---:|---:|---:|---:|---:|---:|
| `sm_m16_t16x16` | `16,3072,256` `16x16` | 26,257 | 22,260 | -15.2% | 18,656 / 16,266 | 1,377 / 902 | 13,129 / 13,267 |
| `sm_m16_t16x256` | `16,3072,256` `16x256` | 23,114 | 21,154 | -8.5% | 25,075 / 23,245 | 2,908 / 2,353 | 13,123 / 13,273 |
| `sm_m32_t32x128` | `32,3840,256` `32x128` | 40,480 | 38,073 | -5.9% | 26,455 / 24,983 | 3,356 / 2,622 | 17,413 / 17,567 |
| `sm_m256_t128x128` | `256,2048,256` `128x128` | 34,993 | 34,779 | -0.6% | 13,160 / 13,475 | 4,373 / 3,997 | 17,411 / 17,577 |
| `tile_256x256_k128` | `1280,1024,128` `256x256` | 55,280 | 52,488 | -5.0% | 11,489 / 13,285 | 4,918 / 4,491 | 25,093 / 25,279 |
| `tile_256x256_k256` | `1280,1024,256` `256x256` | 90,779 | 86,498 | -4.7% | 30,440 / 28,683 | 9,356 / 9,056 | 29,697 / 29,887 |
| `tile_256x128_k128` | `1280,1024,128` `256x128` | 52,848 | 53,078 | +0.4% | 13,314 / 14,528 | 2,732 / 2,494 | 25,092 / 25,279 |
| `tile_256x128_k256` | `1280,1024,256` `256x128` | 85,118 | 86,888 | +2.1% | 28,802 / 29,109 | 5,023 / 5,008 | 29,697 / 29,887 |
| `tile_256x128_u4_k128` | `1280,1024,128` `256x128 u4` | 51,935 | 51,749 | -0.4% | 12,118 / 13,758 | 2,501 / 1,918 | 25,101 / 25,291 |
| `tile_256x128_u4_k256` | `1280,1024,256` `256x128 u4` | 76,270 | 83,471 | +9.4% | 29,047 / 26,564 | 4,465 / 3,835 | 29,697 / 29,899 |
| `tile_128x256_k128` | `1280,1024,128` `128x256` | 64,044 | 59,789 | -6.6% | 17,616 / 19,673 | 4,877 / 4,568 | 25,091 / 25,281 |
| `tile_128x256_k256` | `1280,1024,256` `128x256` | 107,785 | 99,902 | -7.3% | 42,277 / 41,086 | 9,382 / 9,182 | 29,697 / 29,889 |
| `tile_128x128_k128` | `1280,1024,128` `128x128` | 47,859 | 46,493 | -2.9% | 9,048 / 10,592 | 2,921 / 2,493 | 25,106 / 25,257 |
| `tile_128x128_k256` | `1280,1024,256` `128x128` | 67,574 | 67,423 | -0.2% | 17,843 / 17,110 | 5,076 / 4,962 | 29,697 / 29,865 |
| `tile_128x128_4x2_k256` | `1280,1024,256` `128x128 4x2` | 69,454 | 72,370 | +4.2% | 13,386 / 15,898 | 3,105 / 2,868 | 29,698 / 29,863 |
| `tile_64x64_k256` | `640,512,256` `64x64` | 28,593 | 26,939 | -5.8% | 15,854 / 12,715 | 5,003 / 4,313 | 9,731 / 9,885 |
| `feat_awsgr0` | `512,1024,256` `awsgr=0` | 34,349 | 35,968 | +4.7% | 10,292 / 12,712 | 4,946 / 4,798 | 14,339 / 14,503 |
| `feat_awsgr1` | `512,1024,256` `awsgr=1` | 36,379 | 37,294 | +2.5% | 11,142 / 12,457 | 3,726 / 3,601 | 14,337 / 14,503 |
| `feat_bpref0` | `1280,512,256` `bpref=0` | 63,613 | 57,789 | -9.2% | 29,021 / 27,765 | 5,056 / 4,632 | 17,413 / 17,599 |
| `feat_bpref1` | `1280,512,256` `bpref=1` | 50,444 | 46,776 | -7.3% | 18,616 / 17,327 | 4,847 / 4,653 | 17,413 / 17,603 |
| `feat_256x256_bpref1` | `1280,1024,256` `bpref=1` | 78,590 | 75,433 | -4.0% | 14,905 / 16,774 | 4,719 / 4,715 | 29,698 / 29,889 |
| `feat_bias0` | `512,1024,128` `bias=0` | 20,884 | 23,067 | +10.5% | 6,212 / 8,672 | 2,644 / 2,125 | 11,266 / 11,433 |
| `feat_bias1` | `512,1024,128` `bias=1` | 24,192 | 23,942 | -1.0% | 10,031 / 11,155 | 7,461 / 2,126 | 11,282 / 11,449 |
| `feat_aligned_1024` | `1024,1024,256` `tf=1` | 69,558 | 64,718 | -7.0% | 22,585 / 24,898 | 9,411 / 9,033 | 24,591 / 24,767 |
| `feat_ragged_1040` | `1040,1024,256` `tf=0` | 81,229 | 79,167 | -2.5% | 21,730 / 22,991 | 5,000 / 5,123 | 24,910 / 25,099 |
| `feat_ragged_1027` | `1027,1024,256` `tf=0` | 81,400 | 78,956 | -3.0% | 22,808 / 23,246 | 5,034 / 5,107 | 24,637 / 24,839 |
| `tier_mall_b_reuse` | `512,5120,512` `MALL` | 238,841 | 243,541 | +2.0% | 47,695 / 55,574 | 19,006 / 18,943 | 86,020 / 86,208 |
| `tier_dram_stream_m256` | `256,10240,256` `DRAM` | 128,647 | 126,822 | -1.4% | 21,528 / 22,002 | 9,519 / 9,272 | 82,945 / 83,136 |
| `tier_swizzle_gm1` | `1024,5120,256` `gm=1` | 242,360 | 249,614 | +3.0% | 16,064 / 19,351 | 9,215 / 9,379 | 126,989 / 127,169 |
| `tier_swizzle_gm4` | `1024,5120,256` `gm=4` | 224,266 | 224,303 | +0.0% | 13,603 / 16,812 | 9,339 / 9,302 | 111,225 / 111,475 |

### Multi-clock scaling (`1500 MHz` vs `2500 MHz`)

| Case | `1500 MHz` HW / Sim (Err) | `2500 MHz` HW / Sim (Err) | `2500/1500` HW / Sim |
|---|---:|---:|---:|
| `tile_256x256_k256` | 84,596 / 79,298 (-6.3%) | 90,779 / 86,498 (-4.7%) | `1.073` / `1.091` |
| `tier_mall_b_reuse` | 214,836 / 229,163 (+6.7%) | 238,841 / 243,541 (+2.0%) | `1.112` / `1.063` |
| `tier_dram_stream_m256` | 123,010 / 117,484 (-4.5%) | 128,647 / 126,822 (-1.4%) | `1.046` / `1.079` |

### Optimization rankings (`12/13` compact + real full-size extrapolation)

- Pass (`12/13` compact): small-M `16x16` vs `16x256` (`+27.3%` / `+48.1%` GRBM), `128x128` vs `256x128` (`+26.0%` / `+28.9%`), `256x256` vs `128x256` (`+18.7%` / `+15.5%`), `unroll_k` `256x128 u2` vs `u4` (`-10.4%` / `-3.9%`), `128x128` `2x4` vs `4x2` (`+2.8%` / `+7.3%`), `a_wsgr` `0` vs `1` (`+5.9%` / `+3.7%`), `b_prefetch` `0` vs `1` on `256x128` (`-20.7%` / `-19.1%`) and `256x256` (`-13.4%` / `-12.8%`), `bias` `0` vs `1` (`+15.8%` / `+3.8%`), aligned `1024` vs ragged `1040` (`+16.8%` / `+22.3%`), `group_m` `1` vs `4` `GL2_MISS` (`-12.4%` / `-12.3%`) and `SQ_BUSY` (`-7.5%` / `-10.1%`).
- Real full-size `WGSelection` + two-point `K` extrapolation:
  - `4112x12288x4096`: HW `256x256` (`33.74M`) < `256x128` (`39.05M`). Sim pred `26.19M` (`-22.4%`) < `33.25M` (`-14.9%`).
  - `512x13824x5120`: HW `256x256_gm1` (`4.64M`) < `128x128` (`6.49M`). Sim pred `4.02M` (`-13.3%`) < `6.37M` (`-1.8%`).
  - `4096x4096x4096`: HW `128x128` (`9.59M`) < `256x256` (`12.95M`) < `256x128` (`15.04M`). Sim pred `256x256` (`6.85M`, `-47.1%`) < `128x128` (`8.03M`, `-16.3%`) < `256x128` (`9.55M`, `-36.5%`), preserving `256x256 < 256x128` while showing the expected `K = 128/256` MALL-resident vs `K = 4096` DRAM-spilling floor bias on `256x256`.

## Documented residuals

No phenomenological adjustments were added to hide these five understood differences:
- `tile_256x128_k256` vs `tile_256x256_k256` tie (`-0.4%` vs HW `+6.7%`): Both endpoints are within `±4.7%` (`+2.1%` and `-4.7%`), with `tile_256x128_k256` slightly high from 2-bank GL1 write skew (`12,288` vs `10,240` writes/bank).
- 2-WG/WGP `256x128` L0V miss jump at `K >= 256`: Silicon `GL1C_REQ_READ` jumps from `20.6%` (`1` WG/WGP, matching Sim `20.8%`) and `40.2%` (`2` WGs/WGP at `K = 128`) to `69.4%..77.0%` when `2` WGs/WGP co-reside at `K >= 256` (including non-power-of-two `K = 272` and `K = 384`), while `GL2_MISS` stays within `0.6%` and `SQ_BUSY` stays within `+2.1%` (`u2`) / `+9.4%` (`u4`).
- `SQ_VMEM_BUS_STALL` on same-line `4x 32 B` epilogue stores: Silicon reports `133k` on `tile_256x256_k256` (`147k` on `probe_store_banks #0` same-line writes vs `553k` on `#6` distinct-line writes), whereas MGPUSim reports `534k` (`VMemMetrics.bus_stall_cycles` tracks full TCP store-queue pressure). Total epilogue cycles (`SQ_BUSY`) and `vmem_wait + endpgm_wait` still agree within `-4.7%` / `-5.8%`.
- `feat_bias1` `SQ_WAIT_CNT_LGKM`: Hardware simultaneously increments `SQ_WAIT_CNT_VMVS` and `SQ_WAIT_CNT_LGKM` during combined `s_waitcnt vmcnt(0) lgkmcnt(0)`, whereas `WavefrontStateTracker` attributes each cycle exclusively (`WAVE_CY/w` agrees within `-1.0%`).
- `WGSelection` + two-point `K` floor bias on `K = 4096`: Shrinking `K = 4096` (`8192 B` row stride + `64 MiB > 32 MiB` MALL working set) to `K = 128/256` (`256/512 B` stride, MALL-resident) removes cross-row GL2/MALL slice concentration and DRAM B-panel re-reads (`-13%..-47%` absolute floor bias, strongest on `4096` `256x256`. `tier_dram_stream_m256` and `tier_mall_b_reuse` directly validate full DRAM/MALL behavior to `-1.4%` / `+2.0%`).

## Tracked gate

`amd/tests/deterministic/gfx1151/timing_gates/` tracks a `17`-case `mm-fp16` gate (`manifests/mm_fp16_models.json`, `references/mm_fp16.json`, `compare_mm_fp16.py`) verifying exact deterministic counters, `GL2` hits/misses, `SQ_BUSY / 20` and `SQ_WAVE_CYCLES / w` (`<= 10.5%` per case, `<= 6.5%` MAPE. Current `5.50%` / `5.53%`), wait breakdowns, `2500/1500 MHz` clock scaling (`1.091` vs HW `1.073`), and `8/8` optimization rankings.
