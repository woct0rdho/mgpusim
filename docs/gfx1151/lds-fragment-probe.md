# LDS Two-Partition, WMMA Fragment, and Barrier Microkernel Plan

## Status

Planned after `issue-scale-probe.md` and before `load-wmma-dualwave-scheduler.md`.

## Purpose

Both the `mm_fp16` GEMM milestone and `FeatherAttn` bf16 forward are gated by WGP LDS fragment bandwidth and barrier synchronization rather than raw arithmetic (`FeatherAttn` drops from ~54 TFLOPS register-only WMMA to ~40 TFLOPS LDS-fed ceiling, and LDS row-pitch misalignment collapses bandwidth from 234 GB/s to 46 GB/s). Isolating LDS and barriers in a dedicated probe with zero global-memory noise prevents confounding LDS bank/partition behavior with VMEM staging in `load-wmma-dualwave-scheduler.md`.

On gfx1151 (RDNA 3.5 ISA §1.2.2.1 and §12), each WGP provides 128 KiB of LDS (64 KiB max per workgroup) organized as 64 banks of 512x32-bit two-port (1R/1W) RAMs split into two 32-bank partitions, one serving each SIMD pair (`SIMD 0/2` and `SIMD 1/3`). MGPUSim's default GCN3 `LDSUnit` models a flat unpartitioned bank array with legacy 44-cycle `LDSReturnCycles`, which neither captures the two 32-bank partitions nor RDNA 3.5 wave32 `ds_load_b128` WMMA fragment lane duplication.

## Kernel Studies

Implement deterministic HIP/assembly kernels under `amd/tests/deterministic/gfx1151/lds_fragment_probe/` (verifying all outputs bit-for-bit on hardware and functional emulation, and checking `llvm-objdump -d --mcpu=gfx1151` on every kernel):
- Study 1 - Single-wave `ds_load_b128` / `ds_store_b128` latency and `lgkmcnt` hiding:
  - Conflict-free wave32 `ds_load_b128`, `ds_load_b64`, `ds_load_b32`, and `ds_store_b128` latency (`s_waitcnt lgkmcnt(0)` and counted `lgkmcnt(K)` bursts `N = 1, 2, 4, 8`) with `0, 4, 8, 16, 32` VALU filler ops.
- Study 2 - Two-partition 64-bank throughput and bank conflicts across placements:
  - Sweep conflict-free and `2-, 4-, 8-, 16-`way bank-conflicting `ds_load_b128` strides across placement masks `0x01` (1 wave on `SIMD 0`), `0x03` (`wave 0 + wave 1` -> `SIMD 0 + SIMD 2` on the same SIMD pair / CU half, per WGP allocation order `0, 2, 1, 3`), `0x05` (`wave 0 + wave 2` -> `SIMD 0 + SIMD 1` on opposite SIMD pairs / CU halves), `0x0f` (4 waves), and `0xff` (8 waves), in both WGP mode and CU mode (`-mcumode`).
  - Comparing `0x03` (same SIMD pair) vs `0x05` (opposite SIMD pairs) and address bit mapping reveals how addresses map to the two 32-bank partitions and how cross-partition vs intra-partition crossbar arbitration behaves.
- Study 3 - Wave32 WMMA 16x16 fragment reads and pitch/alignment cliff:
  - Reproduce the exact wave32 FP16/BF16 `16x16x16` WMMA LDS fragment load pattern where lanes `16..31` duplicate the addresses of lanes `0..15` (`1 KiB` requested per `512 B` unique fragment. Hardware does not merge duplicate half-wave addresses across the bank crossbar).
  - Sweep matrix row pitches `64 B, 72 B, 128 B, 136 B, 256 B, 272 B` and `16 B`-misaligned base offsets, first with `ds_load_b128` alone and then paired with `1` vs `2` `v_wmma_f32_16x16x16_f16` instructions per loaded fragment at 1 and 4 waves/SIMD (calibrating the ~40 TFLOPS LDS-fed WMMA ceiling).
- Study 4 - `s_barrier` latency and wave arrival skew:
  - Measure `s_barrier` overhead at `1` wave (single-wave bypass), `4` waves (1/SIMD), `8` waves (2/SIMD), and `16` waves (4/SIMD), both synchronized and with deliberate per-wave VALU skew before the barrier (`SQ_WAIT_BARRIER` and ATT).

## Executor Instructions

- Collect fixed-1500 MHz `M(1024) - M(256)` repeat-group slopes sequentially under `gpu_clock.sh` using `rocprofv3` (`SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES`, `SQ_INSTS_LDS`, `SQ_INSTS_VALU`, `SQ_WAIT_INST_LDS`, `SQ_WAIT_CNT_LGKM`, `SQ_WAIT_BARRIER`, `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`) and warm ATT traces (`--grid-x 20`). Run builds, tests, and simulator sweeps in parallel on CPU cores.
- Model RDNA 3.5's two 32-bank 1R/1W LDS partitions, actual `LDSReturnCycles` / issue throughput, and unmerged lane `0..15` / `16..31` bank conflict accounting in `amd/timing/cu/ldsunit.go` (guarded by `arch.RDNA35` so GCN3/CDNA3 tests stay unchanged).
- Model `s_barrier` release latency on RDNA 3.5 if Study 4 shows non-zero post-arrival wakeup cycles beyond single-wave bypass.

## Exit Gate

Before moving to load-wmma-dualwave-scheduler.md:
- Zero regressions on `wmma_dualwave_scheduler`, `load_use_delay_probe`, and `issue_scale_probe`.
- Exact deterministic deltas for `SQ_INSTS_ALL`, `SQ_INSTS_LDS`, `SQ_INSTS_VALU`, and `SQ_WAVES`.
- Study 1 conflict-free LDS load/store latency and counted `lgkmcnt(K)` slopes within 5%.
- Study 2 `0x01, 0x03, 0x05, 0x0f, 0xff` throughput and controlled bank-conflict slopes within 5-7%, with `SQC_LDS_BANK_CONFLICT` directional and quantitative agreement.
- Study 3 WMMA fragment pitch sweep reproduces both the good-pitch ceiling (~234 GB/s, ~40 TFLOPS with WMMA) and the misaligned / `>= 256 B` power-of-two pitch degradation (~46 GB/s) within 7%.
- Study 4 `s_barrier` slopes within 5% (and `< 2` cycles/barrier error on synchronized 4/8/16-wave workgroups).
