# Multi-WGP Cache Hierarchy, Coalescing, Store, and DRAM Bandwidth Probe Plan

## Status

Planned after `load-wmma-dualwave-scheduler.md`, before multi-WGP persistent GEMM (`mm_fp16` / `scaled_mm`) and `FeatherAttn` LLC-tile validation.

## Purpose

`load-use-delay-probe.md` owns single-WGP VMEM ports, the two 32 KiB per-CU L0V caches (including 32 KiB L0V retention, `71.0`-cycle L0V hit wait, directional `0x03` same-CU spill, and single-WGP `1..8`-wave warm-MALL burst scaling once `log2PageSize = 21` removes cold 4 KiB page walks), and the flat post-L2 warm-MALL miss baseline (`~367` cycles on `idealmemcontroller`). Exact GL1/GL2 spill hit latency (such as `0x03` `ring=64`'s `199` body cycles/load / `133` `vmcnt` wait/load) and all off-WGP cache tiers, capacity cliffs, cache-control policies, stores, coalescing, and multi-WGP (`grid-x = 1..20`) memory bandwidth belong to this microkernel:
- 256 KiB GL1 per shader array shared across 10 WGPs (`2` shader arrays x `10` WGPs = `20` WGPs), including the ATT-verified L0I -> GL1/GL2 next-line instruction prefetch pair (`~144`-cycle even-line GL2 hit + `47`-cycle odd-line GL1 prefetch hit) that explains the deferred `fp65536-0xff` `SQ_WAIT_IFETCH` residual from `issue-scale-probe.md`
- 2 MiB GL2 hit latency/capacity and 32 MiB memory-side MALL capacity eviction to LPDDR5X, plus cache-control modifiers (`GLC`, `SLC`, `DLC`, non-temporal/no-allocate hints)
- 256-bit LPDDR5X-8000 (`~221-234 GB/s` measured) DRAM latency (`~532` `vmcnt` wait cycles unloaded) and multi-WGP bandwidth saturation (`GCEA_SARB_*`)
- Vector store / atomic writeback acknowledgement (`s_waitcnt_vscnt`) and read/write turnaround
- Sub-line sectoring and uncoalesced/strided/divergent address generation across 128 B lines / 32 B sectors

## Kernel studies

Implement deterministic kernels under `amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/` with full output verification:
- Study 1 - In-dispatch pointer-chase latency ladder (`L0V -> GL1 -> GL2 -> MALL -> LPDDR5X`):
  - Single-thread / single-wave pointer chase inside one dispatch across ring sizes `8 KiB, 24 KiB, 48 KiB, 128 KiB, 192 KiB, 384 KiB, 1 MiB, 1.5 MiB, 4 MiB, 16 MiB, 64 MiB, 128 MiB`, isolating every hardware cache boundary without AQL launch cache flushes (`GL1C_REQ/MISS`, `GL2C_HIT/MISS`).
  - Repeat key points (`128 KiB, 1 MiB, 16 MiB, 64 MiB`) with cache-policy modifiers (`GLC`, `SLC`, `DLC`) to verify bypass/streaming semantics.
- Study 2 - Multi-WGP GL1, GL2, MALL, and LPDDR5X bandwidth scaling (`grid-x = 1, 2, 5, 10, 20`):
  - Sustained `global_load_b128` burst-16 streaming across `1, 2, 5, 10, 20` WGPs (comparing 10 WGPs packed in one shader array vs 10 WGPs split across both shader arrays via `HW_ID1` verification) at working sets fitting GL1 (`160 KiB`), GL2 (`1.5 MiB`), MALL (`16 MiB`), and DRAM (`128 MiB`).
- Study 3 - Global store throughput and `s_waitcnt_vscnt` acknowledgement:
  - Pure `global_store_b128` / `global_store_b32` and read-modify-write copy streams with `s_waitcnt_vscnt(K)` (`K = 0, 2, 4, 8`) across `1, 4, 8` waves/WGP and `grid-x = 1, 20`.
- Study 4 - Coalescing, element width, and sector/stride penalties:
  - Compare wave32 `global_load_b128`, `b64`, `b32`, `u16` across unit-stride, 128 B-misaligned split, power-of-two strides (`2, 4, 8, 16, 32` elements), and broadcast-same-address (`s_load` vs uniform `global_load`), measuring transaction expansion (`TCP_REQ`, `GL1C_GL2_REQ_READ_32B/64B/128B`).

## Executor instructions

- Run all hardware sweeps strictly sequentially on a verified-idle GPU under `./amd/tests/deterministic/gfx1151/gpu_clock.sh run --target 2500 --` (matching the real sustained `SCLK : FCLK : UCLK` compute-to-memory ratio in `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`. Keep `1500 MHz` for any ATT captures). On Study 1, also measure key tiers (`L0V`, `GL1`, `GL2`, `MALL`, `LPDDR5X`) at both `1500 MHz` and `2500 MHz` (recording `amd-smi metric --clock` UCLK/FCLK) so $\text{Cycles}(f_{\text{SCLK}}) = C_{\text{SCLK}} + T_{\text{ns}} \cdot f_{\text{SCLK}}$ algebraically separates SCLK-domain cache cycles from fixed-nanosecond off-SCLK latency. Run Go builds, tests, and simulator sweeps in parallel on CPU cores.
- Upgrade `amd/samples/runner/timingconfig/gfx1151/builder.go` from a single `1 GHz` clock to explicit picosecond-native Akita clock domains (`SCLK = 2.5 GHz` default for WGP/L0/GL1/GL2, `FCLK` for the 32 MiB MALL, and `UCLK` / `8000 MT/s` for LPDDR5X-8000) and model the explicit 2-shader-array x 10-WGP hierarchy: per-SA 256 KiB GL1 between the per-CU 32 KiB L0V caches and the 2 MiB GL2, a 32 MiB MALL cache component between GL2 and the memory controllers, and calibrated LPDDR5X-8000 controller latency/bandwidth (replacing the fixed-cycle `idealmemcontroller`).
- Replace the legacy GCN3 64 B `computeCoalescingPenalty` (`amd/timing/cu/vectormemoryunit.go`) with RDNA 3.5 128 B line / sector transaction generation matching Study 4.

## Exit gate

Before persistent multi-WGP GEMM and `FeatherAttn` full-grid timing claims:
- Zero regressions on `wmma_dualwave_scheduler`, `load_use_delay_probe`, `issue_scale_probe` (including re-verifying `fp65536-0xff` `SQ_WAIT_IFETCH` once GL1 + next-line instruction prefetch are wired), `lds_fragment_probe`, and `load_wmma_dualwave_scheduler`.
- Study 1 pointer-chase latencies match each resident tier (`L0V`, `GL1`, `GL2`, `MALL`, `DRAM`) within 7%, with matching `GL1C`/`GL2C` hit-rate regimes.
- Study 2 single-WGP to 20-WGP read bandwidth curves match hardware within 10% at `GL1`, `GL2`, `MALL`, and `LPDDR5X` (`~221-234 GB/s` DRAM ceiling).
- Study 3 store/copy bandwidth and `s_waitcnt_vscnt` slopes match within 10%.
- Study 4 coalesced vs strided transaction counts and cycle slopes match within 10%.
