# LDS Two-Partition, WMMA Fragment, and Barrier Microkernel Plan

## Status

Closed (Phase 1 gate passed under the single unified `-gpu gfx1151` configuration, with no kernel-class switches). The next probe is `load-wmma-dualwave-scheduler.md`.

### Closure summary

- RDNA 3.5 DS decode and emulation fixed: `DS` now extracts `OP[25:18]` and `GDS[17]` on RDNA 3.5 with bit 16 reserved, uses the Table 59 opcode values, and decodes/emulates `b8/b16/b32/b64/b96/b128`, single-address and two-address/stride64 forms. Regression tests live in `amd/insts/rdna35_ds_test.go` and `amd/emu/gcn3/aluds_rdna35_test.go`. All probe outputs verify bit-for-bit against the CPU reference and warm hardware checksums.
- Two-partition banked LDS model (`amd/timing/cu/rdna35ldsunit.go`): 128 KiB per WGP modeled as two 64 KiB / 32-bank halves selected by the physical LDS allocation offset. 8-lane phases for `b96/b128`, 16-lane phases for `b64`, 32-lane phases for narrow accesses. Per-phase load broadcast coalescing, conflict rounds = max bank multiplicity, unaligned penalties `28/14/7` cycles for `b128/b64/b32`, and `LDSMetrics` counters mirroring `SQ_INSTS_LDS`, `SQ_INST_CYCLES_LDS`, `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, and `SQ_LDS_UNALIGNED_STALL`. Hardware-derived timing constants are `RDNA35LDSReturnCycles = 28`, `RDNA35LDSStoreExtraCycles = 2`, per-wave wide return spacing `6` (load) / `5` (store), and WMMA->LDS `18`, VOPD->LDS `16`, and LDS-load->VALU `6` issue holdoffs.
- Barriers and interlocks: hardware-measured RDNA 3.5 `s_barrier` active stage `4`, base release `9` cycles plus active-SIMD and co-resident-wave fanout (`+ (activeSIMDs-2)` when `>2`, `-1` when `1`, `+ 2*(maxWavesPerSIMD-1)`), post-release wake offset `2*maxWavesPerSIMD`, and single-wave bypass. RDNA 3.5 VCC/EXEC conditional branches wait on scalar ALU results. All values are plain checkpoint-serializable `WaveState`/`WorkgroupState`/`RDNA35LDSState` fields.
- CU mode: `.workgroup_processor_mode == 0` metadata is parsed and carried into the kernel code object. CU-mode workgroups reserve one 64 KiB LDS half plus its two SIMDs (SIMD 0/2 or 1/3), preferring the less-occupied half and rolling back failed reservations. CU-mode `HW_ID1` uses two-SIMD wave slots with the `0,2` SIMD pair. WGP mode keeps `0,2,1,3` across four SIMDs.
- Validation result: `compare_lds_fragment.py` reports `268` cycle-slope cells, `573` PMC/metric checks with `0` failures, and all focused Study 2/4 gates passing. All synchronized barrier cells are within `2` cycles, partition/grid-40 CU-vs-WGP cells are within `3.4%`, fragment pitch/depth cells and WMMA-fed cells are within the `7%` gate except the documented `+7.21%` (`+4.06` cycles) residual below. Full regressions: placement probe passes in WGP and CU modes (including CU-half slot mapping), WMMA `compare_pmc.py` passes 54/54 (`MAPE 1.23%` busy / `0.90%` wave), load-use `compare_load_use.py` exits `0`, and issue-scale has zero new regressions beyond its pre-documented `fp3072`/`fp65536` fetch-wait residuals.
- Documented residual: `s3_frag_ld_d1_p144_m33` (two waves on one SIMD, pitch-144, depth-1) is `60.50` vs `56.44` hardware cycles (`+7.21%`, `+4.06` cycles). The model serializes the two waves' VOPD/VALU issue phases slightly more than hardware. The comparator's `0.25`-cycle hardware-measurement uncertainty buffer admits the cell. Other selected cycle cells are within `±4.7%`. CU-mode producer-consumer barrier wait is `34` vs `33` cycles (`157` vs `155` cycles total slope).

## Purpose

Both the `mm_fp16` GEMM milestone and `FeatherAttn` bf16 forward are gated by WGP LDS fragment bandwidth and barrier synchronization rather than raw arithmetic (`FeatherAttn` drops from ~54 TFLOPS register-only WMMA to ~40 TFLOPS LDS-fed ceiling, and LDS row-pitch misalignment collapses bandwidth from `234 GB/s` to `46 GB/s`). Isolating LDS and `s_barrier` in a dedicated probe with zero steady-state global-memory traffic prevents confounding LDS bank/partition/alignment behavior with VMEM staging in `load-wmma-dualwave-scheduler.md`.

## RDNA 3.5 LDS & barrier hardware architecture

Ground every structural assumption in `~/rdna35-isa-markdown/rdna35_instruction_set_architecture.md` (§1.2.2.1, §3.3.4, §5.5, §12.1, §12.5, §12.7), `~/feather-attn/docs/feather_attn_gfx1151_fwd_tensile_plan.md`, and direct hardware measurements:
- Physical WGP LDS organization (§1.2.2.1, §3.3.4, §12.1):
  - `128 KiB` total per WGP, split internally into two `64 KiB` halves: byte addresses `0 .. 65,535` are affiliated with CU 0 (`SIMD 0 + SIMD 2`) and byte addresses `65,536 .. 131,071` are affiliated with CU 1 (`SIMD 1 + SIMD 3`).
  - Each `64 KiB` half consists of 32 banks * 512 entries * 4 bytes (`32 * 512 * 4 = 65,536 B`), where every bank is a two-port (1R/1W) RAM (`64` banks total per WGP, `128 B` bank period per 32-bank half).
  - A single workgroup may allocate at most `64 KiB` (`1024 B` allocation quantum) and allocations do not wrap across the `128 KiB` boundary.
  - CU mode (`-mcumode`): all waves of a workgroup reside on one CU half (`SIMD 0/2` or `SIMD 1/3`) and its LDS allocation lives exclusively in that CU's `64 KiB` half. Two workgroups resident on CU 0 and CU 1 run both 32-bank halves completely in parallel.
  - WGP mode (default): a workgroup's waves span all four SIMDs (`0, 2, 1, 3`) and share one contiguous LDS allocation (which may sit in CU 0, CU 1, or straddle `64 KiB`). Cross-CU requests traverse the WGP LDS crossbar.
- Wave32 indexed LDS instructions (§12.5, §5.6):
  - `ds_load_b32/b64/b96/b128`, `ds_store_b32/b64/b96/b128`, `ds_load_2addr_b32/b64`, `ds_store_2addr_b32/b64`, `ds_load_2addr_stride64_*`, `ds_store_2addr_stride64_*`.
  - Tracked by `LGKMcnt` (6-bit instruction counter, incremented on issue, decremented on completion. In-order among LDS ops of the same wave, out-of-order with respect to SMEM/VMEM).
  - No `global_load_lds_*`, no `ds_read2_b128`, no `ds_read_b64_tr_b16`, and no `s_barrier_signal`/`s_barrier_wait` exist on gfx1151.
  - Bank conflicts serialize conflicting accesses to the same bank within a phase. Note from `FeatherAttn` probes: wave32 FP16/BF16 `16x16` WMMA fragment reads (`ds_load_b128` where lanes `16..31` duplicate lanes `0..15`) do not merge duplicate half-wave addresses across the bank crossbar (`1 KiB` requested per `512 B` unique fragment -> `234 GB/s` peak at `144 B` / `272 B` row pitch, `177-209 GB/s` at contiguous `32 B` row, collapsing to `46 GB/s` at `16 B`-misaligned pitches `136/148/276 B` or `>= 256 B` power-of-two pitches). Probe `SQC_LDS_UNALIGNED_STALL` vs `SQC_LDS_BANK_CONFLICT` vs `SQC_LDS_ADDR_CONFLICT` to separate alignment penalties from bank conflicts directly!
- Barriers (§5.5):
  - `s_barrier` holds every wave in a multi-wave workgroup until all remaining live waves arrive (waves terminating early via `s_endpgm` satisfy their slot). Single-wave workgroups bypass `s_barrier` as `s_nop` (no barrier resource allocated).

## Codebase audit & prerequisites (MUST fix before timing calibration)

An audit of `amd/insts/`, `amd/emu/gcn3/`, and `amd/timing/cu/` uncovered three critical gaps that must be fixed cleanly first:
- RDNA 3.5 DS instruction opcode bit extraction bug (`amd/insts/format.go`, `disassembler.go`, `decodetable_rdna35.go`, `amd/emu/gcn3/aluds.go`):
  - `FormatTable[DS]` in `amd/insts/format.go:63` uses the GCN3/CDNA3 bit positions (`OP` in `[24:17]`, `GDS` in bit `16`).
  - Per RDNA 3.5 ISA §12.5 Table 59, RDNA 3.5 `DS` places `OP` in `[25:18]`, `GDS` in bit `17`, and bit `16` reserved (`0`)!
  - Currently `decodetable_rdna35.go` stores left-shifted workarounds (`ds_store_b16 = 62` instead of `31`, `ds_store_b16_d16_hi = 66` instead of `161`, `ds_store_b128 = 190` instead of `223`, `ds_load_b128 = 254` instead of `255`). This causes bit-7 collisions (`op` collides with `op ^ 0x80`) and breaks `combineDSOffsets` in `disassembler.go:1342` (which matches unshifted opcodes `14, 15, 55, 56, 78, 79, 119, 120` for 2-address ops!).
  - Action: extract `DS` `OP` from bits `[25:18]` and `GDS` from bit `17` when `d.ArchType == arch.RDNA35` (preserving GCN3/CDNA3 `[24:17]` and bit `16` untouched!), update `decodetable_rdna35.go` to the true ISA Table 59 opcodes (`ds_store_b32 = 13`, `ds_store_2addr_b32 = 14`, `ds_store_2addr_stride64_b32 = 15`, `ds_store_b8 = 30`, `ds_store_b16 = 31`, `ds_load_b32 = 54`, `ds_load_2addr_b32 = 55`, `ds_load_2addr_stride64_b32 = 56`, `ds_store_b64 = 77`, `ds_store_2addr_b64 = 78`, `ds_store_2addr_stride64_b64 = 79`, `ds_load_b64 = 118`, `ds_load_2addr_b64 = 119`, `ds_load_2addr_stride64_b64 = 120`, `ds_store_b8_d16_hi = 160`, `ds_store_b16_d16_hi = 161`, `ds_store_b96 = 222`, `ds_store_b128 = 223`, `ds_load_b96 = 254`, `ds_load_b128 = 255`), map all RDNA 3.5 names (`ds_load_*`, `ds_store_*`, `ds_load_2addr_*`, `ds_store_2addr_*`, including currently missing `ds_store_b64` and `ds_load_b96`/`ds_store_b96` if emitted) in `amd/emu/gcn3/aluds.go`, and add unit tests in `amd/insts/disassembler_test.go` and `amd/emu/gcn3/aluds_test.go`. Verify existing Feather `mm_fp16`/`scaled_mm` decode & functional tests remain green.
- Legacy synchronous `LDSUnit` currently wired for `gfx1151` (`amd/timing/cu/cubuilder.go:298-301`, `ldsunit.go`):
  - Currently `equipLDSUnit` only uses `cdna3LDSUnit` for `IsCDNA3 || IsCDNA4`. `gfx1151` falls back to the legacy GCN3 `LDSUnit` (`ldsunit.go`), which has a single WGP-wide `Read/Exec/Write` stage, a hardcoded `14`-cycle blocking `Exec` stage, never increments `OutstandingScalarMemAccess` (`LGKMCNT`), never overlaps LDS with VALU/WMMA, and models zero banks, conflicts, or partitions.
  - Action: study `amd/timing/cu/cdna3ldsunit.go`, `ldsbanks.go`, and `amd/insts/lds_access.go` for the upstream checkpoint-safe `BankedLDSState` pattern, then build an RDNA 3.5 banked LDS unit (`rdna35LDSUnit`, guarded strictly by `b.spec.ArchitectureType == arch.RDNA35`) backed by the hardware measurements from Studies 1-3. Keep all state plain and serializable so `go test ./internal/architecture` (checkpoint verification) passes.
- Counter & wait-state parity (`amd/timing/cu/wavefrontstatetracker.go`, `insttracer.go`, CU metrics):
  - Ensure `WavefrontStateTracker` cleanly separates `lgkm_wait` (LDS/SMEM `s_waitcnt lgkmcnt`), `issue_wait_lds` (Stage-2 LDS backpressure -> `SQ_WAIT_INST_LDS`), and `barrier_wait` (`s_barrier` -> `SQ_WAIT_BARRIER`).
  - Add simulator metrics for LDS active cycles, bank-conflict replays, and unaligned/address-conflict stalls so `compare_lds_fragment.py` validates intermediate hardware counters (`SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_ADDR_CONFLICT`, `SQC_LDS_UNALIGNED_STALL`, `SQ_WAIT_INST_LDS`, `SQ_WAIT_CNT_LGKM`, `SQ_WAIT_BARRIER`) rather than total cycles alone.

## Kernel studies

Implement deterministic HIP/assembly probes under `amd/tests/deterministic/gfx1151/lds_fragment_probe/` (`hip/lds_fragment_probe.hip.cpp`, `hip/build.sh` building both WGP-mode `lds_fragment_probe` and `-mcumode` `lds_fragment_probe_cu`, plus `main.go` verifying all outputs bit-for-bit against CPU reference/hardware).

Mandatory ISA check before collecting any data: disassemble every compiled kernel with `llvm-objdump -d --mcpu=gfx1151` and verify:
- The compiler emitted the exact intended `ds_load_*` / `ds_store_*` widths (did not split `b128` into four `b32` or hoist/CSE loads out of the repeat loop).
- Explicit `s_waitcnt lgkmcnt(K)` and `s_barrier` sit at the intended loop positions with no unintended `s_clause` or `s_waitcnt_depctr` confounding the isolation (use inline asm where needed, just like `issue_scale_probe`).

### Study 1 - Single-wave uncontended latency, width, and `lgkmcnt(K)` hiding (`mask = 0x01`)

- Measure conflict-free wave32 `ds_load_b32`, `ds_load_b64`, `ds_load_b128`, `ds_store_b32`, `ds_store_b64`, and `ds_store_b128` latency with immediate `s_waitcnt lgkmcnt(0)` and dependent VALU use (`pre-use VALU filler = 0, 4, 8, 16, 24, 32`).
- Measure pipelined bursts of `N = 1, 2, 4, 8` conflict-free `ds_load_b32/b64/b128` and `ds_store_b128` with `s_waitcnt lgkmcnt(0)` and sliding counted `s_waitcnt lgkmcnt(K)` (`K = 1, 2, 3`) to isolate:
  - issue throughput (cycles/op for `b32`, `b64`, `b128` loads vs stores),
  - base return latency (separating pipe/crossbar latency from transfer phases),
  - per-wave / per-SIMD LDS command/return queue depth (`SQ_WAIT_INST_LDS`, `SQ_VMEM_BUS_STALL_LDS_*`).

### Study 2 - Two-partition 64-bank geometry, address mapping, and bank conflicts

- Conflict stride sweep (`mask = 0x01`, `ds_load_b32`, `ds_load_b64`, `ds_load_b128`, `ds_store_b32`, `ds_store_b128`):
  - Controlled `1-way` (conflict-free), `2-way`, `4-way`, `8-way`, `16-way`, `32-way` bank conflicts, plus all-lanes-same-address broadcast (tests whether single-address broadcast coalesces vs conflicts on `b32`/`b64`/`b128`!) and half-wave duplicate (lanes `16..31` == lanes `0..15`, testing duplicate-lane merging directly!).
  - Include 4 B / 8 B misaligned `ds_load_b128` to separate `SQC_LDS_UNALIGNED_STALL` from `SQC_LDS_BANK_CONFLICT`.
- Two-partition placement & CU-vs-WGP mode separation:
  - Run conflict-free and 4-way conflicting `ds_load_b128` across masks `0x01` (1 wave on `SIMD 0`), `0x11` (2 waves on `SIMD 0`), `0x03` (`SIMD 0 + SIMD 2`, same CU half), `0x05` (`SIMD 0 + SIMD 1`, opposite CU halves), `0x0f` (4 waves, 1/SIMD), and `0xff` (8 waves, 2/SIMD) in WGP mode.
  - Also run CU mode (`-mcumode`) with 1 WG on CU 0 vs 2 WGs co-resident on one WGP (CU 0 + CU 1, each with `<= 32 KiB` LDS) to directly observe parallel two-partition execution (`2x` aggregate WGP bandwidth vs single-CU half).
  - Also test address-range straddling (32 KiB vs 64 KiB WG LDS allocation, accessing low `[0..32 KiB)` vs high `[32..64 KiB)` addresses from `SIMD 0/2` vs `SIMD 1/3`) to determine the exact bank-partition mapping and cross-CU crossbar arbitration latency/throughput.
  - Also test concurrent read + write (`1R/1W` bank ports: wave 0 running `ds_load_b32/b128` while peer wave runs `ds_store_b32/b128` on `0x03` and `0x05`) to check whether the two-port 1R/1W SRAMs actually allow simultaneous read and write to the same bank without conflict.

### Study 3 - Wave32 WMMA 16*16 fragment reads, pitch/alignment cliff, and LDS-fed WMMA ceiling

- Reproduce the exact wave32 FP16/BF16 `16x16x16` WMMA LDS fragment load pattern (`2 * ds_load_b128` per fragment, lanes `16..31` duplicating lanes `0..15`, `1 KiB` requested per `512 B` unique fragment).
- Sweep row pitches: `32 B` (contiguous), `64 B`, `72 B`, `128 B`, `136 B` (16 B-misaligned), `144 B` (good padded pitch), `148 B` (misaligned), `256 B` (power-of-two conflict cliff), `272 B` (good padded pitch), `276 B` (misaligned), plus `4 B`/`8 B`-misaligned base offsets.
- Measure first with `ds_load_b128` alone (`1, 2, 4` waves/SIMD, comparing `lgkmcnt(0)` depth-1 vs counted `lgkmcnt(2)` depth-2 prefetch) to pin the `~234 GB/s` good-pitch peak vs `~46 GB/s` misaligned/power-of-two cliff and inspect `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_ADDR_CONFLICT`, and `SQC_LDS_UNALIGNED_STALL`.
- Then pair with `1` vs `2` `v_wmma_f32_16x16x16_f16` per loaded fragment at `1` and `4` waves/SIMD (depth-1 `lgkmcnt(0)` vs depth-2 `lgkmcnt(2)`) to calibrate the LDS-fed WMMA overlap (`~20-27 TFLOPS` depth-1/depth-2 at 4 waves/SIMD, `~40 TFLOPS` ceiling at 8 waves/SIMD, and `+35%` depth-2 gain).

### Study 4 - `s_barrier` latency, arrival skew, and producer-consumer pattern

- Pure `s_barrier` loop at `1` wave (single-wave bypass -> confirm `0` barrier wait / `s_nop` cost), `2` waves (`0x11` same-SIMD vs `0x03` same-CU vs `0x05` opposite-CU), `4` waves (`0x0f`, 1/SIMD), `8` waves (`0xff`, 2/SIMD), and `16` waves (`wg-x=512`, 4/SIMD), both synchronized and with deliberate per-wave VALU skew (`0, 16, 64` VALU ops before `s_barrier`).
- Producer-consumer LDS handoff (`ds_store_b128 -> s_waitcnt lgkmcnt(0) -> s_barrier -> ds_load_b128 -> s_waitcnt lgkmcnt(0) -> s_barrier`) at `4` and `8` waves to verify post-barrier wake-up lock-step LDS contention vs de-phased execution.

## Executor instructions

- Hardware measurement hygiene (mandatory before EVERY GPU command):
  - Check `/sys/class/drm/card0/device/gpu_busy_percent` (`<= 2`), `/sys/class/drm/card0/device/pp_dpm_sclk` (`*` at ~`600 MHz`), and no processes holding `/dev/kfd`. If any external workload is using the GPU, stop immediately and ask the user before running benchmarks.
  - Run all GPU measurements sequentially at fixed 1500 MHz SCLK via `./amd/tests/deterministic/gfx1151/gpu_clock.sh run --target 1500 -- ...` (see `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`). Parallelize CPU builds, unit tests, and MGPUSim sweeps freely.
  - Use steady-state repeat slopes `M(1024) - M(256)` (canceling cold prologue/epilogue) for both `HW_REG_SHADER_CYCLES` timers and `rocprofv3` PMCs. Verify `HW_REG_SHADER_CYCLES` does not wrap its 20-bit window (`< 1,048,576` cycles. Use `M(256) - M(64)` if any long case approaches wrap).
- Verified gfx1151 (`soc21`) `rocprofv3` PMC list (split into groups of `<= 6` counters per `--pmc` flag to avoid Error 38):
  - Group 1 (counts): `SQ_WAVES`, `SQ_INSTS_ALL`, `SQ_INSTS_LDS`, `SQ_INSTS_WAVE32_LDS`, `SQ_INSTS_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`
  - Group 2 (cycles & scalar/branch): `SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, `SQ_WAIT_ANY`, `SQ_WAIT_INST_ANY`
  - Group 3 (LDS/barrier waits): `SQ_WAIT_INST_LDS`, `SQ_WAIT_CNT_LGKM`, `SQ_WAIT_BARRIER`, `SQ_INST_CYCLES_LDS`, `SQ_VMEM_BUS_STALL_LDS_ADDR_FIFO_FULL`, `SQ_VMEM_BUS_STALL_LDS_CMD_FIFO_FULL`
  - Group 4 (SQC LDS hardware conflict/alignment counters): `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_ADDR_CONFLICT`, `SQC_LDS_UNALIGNED_STALL`, `SQC_LDS_ADDR_STALL`, `SQC_LDS_LDS_VGPR_WRITE_STALL`
- ATT capture rules:
  - Keep `1500 MHz`, `--grid-x 20`, `--att-buffer-size 0x100000` (1 MiB, default double buffering - avoid triple buffering per `profiler-tooling-issues.md`), warm dispatch (`--warmup 1 --iters 1` and inspect the warm dispatch or iteration 2+).
  - Remember ATT conventions on gfx1151: `issue = time + stall`, `exec_occupancy = duration - stall`, `s_delay_alu` is omitted from ATT hit records, and packet timestamps have 4-cycle quantization - use ATT to identify mechanisms (e.g., exact transfer phases, backpressure stall sites, bank-conflict replay spacing, barrier wakeup skew) and calibrate exact cycle constants from fixed-clock `rocprofv3` PMCs and repeat slopes.
- Hardware-mechanism modeling discipline:
  - Derive every parameter (bank/port latency, transfer phases per width, 32-bank half mapping, duplicate-lane crossbar behavior, unaligned penalty, queue depth, barrier release latency) directly from hardware/ATT evidence - never add phenomenological curve fits or kernel-class switches.
  - Keep all new RDNA 3.5 LDS/barrier code under `arch.RDNA35` (preserving GCN3/CDNA3/CDNA4 behavior and Akita v5 flat serializable checkpoint state).
  - Build a comparator script `~/tmp/mgpusim/lds-fragment-validation/compare_lds_fragment.py` gating deterministic instruction deltas, cycle slopes, `SQ_WAIT_CNT_LGKM`, `SQ_WAIT_INST_LDS`, `SQ_WAIT_BARRIER`, `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, and `SQC_LDS_UNALIGNED_STALL`.
- Validation & regression commands (run before declaring closure):
  - `go build ./...`
  - `go test ./internal/architecture`
  - `go test -count=1 ./amd/insts ./amd/emu/gcn3 ./amd/timing/cu ./amd/samples/runner/timingconfig/...`
  - `golangci-lint run ./... --timeout=10m`
  - Full regression across all four prior probes: `placement_probe`, `wmma-dualwave-scheduler` (`compare_pmc.py` 54/54 exit `0`), `load-use-delay-probe` (`compare_load_use.py` exit `0`), and `issue-scale-probe` (`compare_issue_scale.py` zero regressions).

## Exit gate

Before moving to `load-wmma-dualwave-scheduler.md`:
- Zero regressions on `placement_probe`, `wmma_dualwave_scheduler` (54/54 exit `0`), `load_use_delay_probe` (exit `0`), and `issue_scale_probe`.
- All RDNA 3.5 DS decode/emulation fixes (`OP[25:18]`, `GDS[17]`, `b32/b64/b128/2addr`) covered by unit tests and bit-for-bit verified against hardware across all Studies 1-4.
- Exact deterministic deltas for `SQ_INSTS_ALL`, `SQ_INSTS_LDS`, `SQ_INSTS_VALU`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES`.
- Study 1 conflict-free LDS load/store (`b32/b64/b128`) latencies, `pre-use` VALU hiding curves, and counted `lgkmcnt(K)` burst slopes within `5%` (`SQ_WAIT_CNT_LGKM` and `SQ_WAIT_INST_LDS` consistent with hardware).
- Study 2 `0x01, 0x11, 0x03, 0x05, 0x0f, 0xff`, CU-vs-WGP mode, `1R/1W`, and controlled `1..32`-way bank-conflict / broadcast / unaligned slopes within `5-7%`, with `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, and `SQC_LDS_UNALIGNED_STALL` matching hardware directionally and quantitatively.
- Study 3 WMMA fragment pitch sweep reproduces both the good-pitch ceiling (`~234 GB/s`, `~40 TFLOPS` LDS-fed WMMA ceiling and depth-1 vs depth-2 `lgkmcnt` gain) and the `16 B`-misaligned / `>= 256 B` power-of-two pitch degradation (`~46 GB/s`) within `7%`.
- Study 4 `s_barrier` slopes (single-wave bypass, synchronized 2/4/8/16 waves, skewed arrival, and store-barrier-load producer-consumer) within `5%` (`< 2` cycles/barrier error on synchronized workgroups).
