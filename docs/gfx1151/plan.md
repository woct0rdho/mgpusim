# gfx1151 / RDNA 3.5 Emulator Plan

## Goal

Develop a gfx1151 emulator that can reproduce both architectural behavior and the low-level hardware properties that determine kernel performance.

The long-term purpose is not only to predict total runtime. The emulator should expose and explain mechanisms that are difficult or impossible to observe reliably with tools such as `rocprofv3`, including:
- wave32 placement and residency within a WGP
- scheduler selection, ready-wave population, and wave-lifetime effects
- instruction fetch, decode, prefetch, and clause behavior
- dependency and scoreboard delays
- WMMA and VOPD issue behavior
- VMEM completion, load-use delay, and overlap with compute
- LDS sharing, bandwidth, bank conflicts, and barriers
- the interaction of these mechanisms under high-occupancy, high-workload kernels

Once calibrated, the emulator should be usable to guide real GPU kernel optimization when small changes in scheduling, resource allocation, instruction ordering, or memory overlap materially affect performance.

## Development strategy

The work proceeds in increasing levels of complexity.

### Phase 1: Focused microkernels

Use small kernels that isolate one hardware property at a time. Each probe must first be functionally correct on both hardware and the emulator. Hardware measurements then become calibration targets for the timing model.

Current microkernel status:
- `placement-probe.md`: Complete. WGP/CU placement and `HW_ID1` slot behavior.
- `wmma-dualwave-scheduler.md`: Complete. Register-only WMMA/VALU/VOPD scheduling and compute pipe behavior.
- `load-use-delay-probe.md`: Complete. Single-WGP VMEM latency, L0V retention, hiding, burst scaling, and per-CU return ordering.
- `issue-scale-probe.md`: Complete. SALU/branch, arbitration, clauses/priority/sleep, `depctr`, and L0I/front-buffer behavior.
- `lds-fragment-probe.md`: Complete. Two-partition LDS, WMMA fragment access, barriers, and related pipeline mechanisms.
- `wmma-hazard-and-vgpr-probe.md`: Complete. Shared 8-entry VALU/WMMA post-issue FIFO, two-stage `s_delay_alu`, staging-slot-owner SALU backpressure, and same-SIMD VGPR-port arbitration.
- `vmem-burst-port-probe.md`: Complete. Single-WGP RDNA 3.5 VMEM front-end, SQ->TA bus, TA queue, L0V ports, TD return bus, store bus, `vmcnt`/`vscnt` ceiling, and `VA_VDST`/`VM_VSRC` interlocks.
- `load-wmma-dualwave-scheduler.md`: Complete. Combined VMEM+LDS+WMMA software-pipelined staging, single-ported 32-bank LDS partitions, shared MEM/LDS issue port and operand bus, `s_clause` bus ownership, and `sleep_wait`.
- `cache-hierarchy-bw-probe.md`: Complete. Multi-WGP, multi-clock 5-tier hierarchy (`L0V` -> `GL1` -> `GL2` -> `MALL` -> `LPDDR5X`), `wnacache` subline byte-valid write-allocate (zero RFO), `lineadapter` dirty-sector beats, `fairconn` xbars, `L0S`/`SMEM`, `buffer_gl0_inv`, cached `scratch_*`, 2D tile reuse, and partial-line stores.
- `launch-epilogue-valu-probe.md`: Complete. Dual-clock CP/MEC launch/completion, 2-SE SPI pacing, balanced SIMD allocation, multi-WG co-residency, `s_sendmsg(MSG_DEALLOC_VGPRS)`, epilogue `ds_store_b16`/`d16_hi` + quad-paired `ds_load_b128`, hot VALU/SALU/SFPU/`TRANS32`/`v_cmpx_*`/SMEM `s_clause`, physical 4-bank WMMA cadence, and RDNA 3.5 interlock fixes.
- `overload-latch-probe.md`: Diagnostic only. Its synthetic load-only threshold is not a universal gate.

Profiler limitations and trustworthy measurements for the load/WMMA work are tracked in `profiler-tooling-issues.md`.

### Phase 2: FP16 matrix multiplication milestone

Complete (see `mm-fp16-validation.md` and the tracked `mm-fp16` timing gate in `amd/tests/deterministic/gfx1151/timing_gates/README.md`). Feather `mm_fp16` validated across 27 representative compact cases (`4.58%` `SQ_BUSY / 20` MAPE, exact instruction/L0V/LDS/bus counters, `12/13` compact optimization rankings) plus multi-clock (`1500`/`2500 MHz`) and `WGSelection` + two-point `K` real-workload extrapolation. Three silicon-backed timing refinements (`INST_PREF_SIZE` + GL1-side `256 B` pair prefetch, per-GL1-bank `2`-cycle store cadence, and 16-slice `256 B` MALL + 16-subchannel `LPDDR5X-8000`) closed the remaining gaps while keeping all nine Phase 1 gates green.

### Phase 3: More complicated kernels

After the FP16 milestone, generalize the model and validation method to kernels with additional data types, control flow, memory patterns, and scheduling interactions. The current Feather `scaled_mm` family is the first mixed-precision extension, while `FeatherAttn` bf16 D128 forward (`~/feather-attn/csrc/fwd/bf16/`) is the primary Phase 3 validation target (FP8 attention is deferred, and backward `bwd` is deferred to a later milestone).

New instructions and timing mechanisms should be added from evidence supplied by the next target workload rather than by silently falling back to legacy GCN behavior.

`FeatherAttn` bf16 D128 forward is not a larger GEMM: it runs two BF16 WMMA streams with an online softmax (`v_exp_f32`, `v_permlanex16_b32`, `v_readlane_b32`, `v_perm_b32`, `v_max3_f32`), reads duplicated-half-wave fragments from LDS with counted `lgkmcnt(N)` prefetching, stages K/V through VMEM, and writes `global_store_d16_hi_b16` epilogues. All decode/emulation gaps across the `8` compiled specializations and the pre-validation microkernel `attn-pipe-probe.md` (tracked `attn-pipe` gate) are now closed. Next is validating the full `FeatherAttn` bf16 D128 forward kernel against silicon.

## Target platform

- GPU: Radeon 8060S, gfx1151 / RDNA 3.5
- Wave size: 32 lanes
- Hardware organization (AMD GPU specifications and RDNA 3.5 ISA. The model should use these values, not the current defaults):
  - 40 physical CUs, 20 WGPs, 2 shader engines * 2 shader arrays (`4` physical SAs * `5` WGPs), 4 SIMD32 units per WGP
  - wave32 native. wave64 runs as two wave32 passes. 16 resident wave slots per SIMD
  - 768 KiB VGPR file per WGP (49,152 lane-dwords per SIMD, 1536 VGPRs per lane), 32 KiB SGPR file per WGP
  - 128 KiB LDS per WGP, 64 KiB maximum per work-group, 64 banks in two 32-bank partitions (one per SIMD pair)
  - 32 KiB L0 vector per CU (`8` sets * `32` ways strict LRU, GF(2) XOR. Two per WGP), 16 KiB L0 scalar per WGP (`4`-way GF(2) XOR), 32 KiB L0 instruction per WGP (with `COMPUTE_PGM_RSRC3.INST_PREF_SIZE` launch preload and GL1-side `256 B` pair prefetch), 256 KiB GL1 per physical shader array (`4 * 256 KiB` total, `4` banks * `64 KiB`, `256 B` interleave, `2`-cycle per-bank store cadence), 2 MiB GL2 (`8 * 256 KiB`, `256 B` interleave), 32 MiB MALL (`16 * 2 MiB`, `256 B` `addr[11:8]` interleave, `64 B` lines, `2133 MHz` FCLK behind `8` shared `64 B/FCLK-cy` R+W GCEA ports)
  - 256-bit LPDDR5X-8000 (`16` subchannels at `230 MHz`, `235.5 GB/s` aggregate), shared with the CPU
  - WMMA runs on the per-SIMD matrix/VALU hardware (32 dot2 passes per wave32 FP16/BF16 WMMA). ATT, `wmma-dualwave-scheduler.md`, and `wmma-hazard-and-vgpr-probe.md` establish one-cycle issue into a shared eight-entry per-SIMD post-issue FIFO (`5` execution-queue + `3` staging entries), `33` cycles for independent/cross-wave `A == B` vs `34` cycles for same-wave C-reuse or distinct `A != B`, two-stage `s_delay_alu` release (`+9` uncongested, credit-promoted when congested), 1-cycle `VALU -> WMMA` switch turnaround, staging-slot-owner SALU backpressure, and a priority-preserving `[Start+8, Start+13)` same-SIMD VGPR-port window.
- Target frequency and power: 1.5 GHz base, 2.9 GHz boost. APU power modes and CPU/GPU sharing make clocks workload-dependent, so record clock/power telemetry or normalize to cycles.
- Current logical-WGP scaffold and remaining per-CU, LDS-partition, and cache-hierarchy placeholders: `timing-infrastructure.md`.
- Primary FP16 milestone source:
  - `~/feather-ops/csrc/hip_kernel_fp16.cu`
- Initial mixed-precision extension:
  - `~/feather-ops/csrc/hip_kernel.cu`

Hardware behavior measured on this machine is the source of truth when documentation, compiler descriptions, profiler output, and observed execution disagree.

## Timing model strategy

The purpose of the timing model is to expose mechanisms that rocprof, RGP, and ATT cannot fully observe: per-cycle scheduler arbitration, operand-bank and VGPR-port conflicts, MSHR and queue occupancy, MALL and coherent-station state, GCEA/SARB arbitration, hidden structural stalls, and counterfactuals that hardware cannot run. rocprof already has good gfx1151 coverage. ATT is trace-only on gfx1151 but explicitly validated there. Use those tools as constraints and validation, not as the model.

Build the model in this order:
- Establish counter parity: make the simulator emit the same observable quantities as hardware (issue counts by type, wait reasons, cache hit/miss, LDS conflicts, queue stalls) and compare them on isolated microkernels.
- Model the structural pipeline: wave issue and arbitration, VOPD pairing and VGPR-bank constraints, clauses, delay_alu, depctr, scoreboards, VALU classes, WMMA dependencies, and the two-partition LDS.
- Model the staging path explicitly: per-CU VMEM issue port, per-wave in-flight tracker, counted waits, LDS fragment access shape, lane duplication, pitch, and barrier/de-phasing.
- Model the memory hierarchy explicitly: L0V/L0S/L0I, GL1, GL2, MALL at the coherent stations, GCEA/SARB, LPDDR5X, MSHRs and queues, cache policies, write-combining, atomics, and CPU coherency probes.
- Model interaction: compute-load overlap, WMMA/load overlap, fetch pressure, barriers, wave lifetime, and clock/power state. Compute-load overlap includes the shared, in-order VMEM completion queue across waves that RDNA 3.5 inherited from RDNA 3 (RDNA 4 removed it): a wave's `s_waitcnt vmcnt` waits behind earlier requests of other waves. Treat the completion queue as a mechanism to test per shape rather than a global threshold.
- Validate on held-out Feather and microkernel matrices. A total-time match with wrong counters is not a pass.

Attention-shaped evidence prioritizes separating the two CUs inside each logical WGP (per-CU VMEM ports and 32 KiB L0V caches, two-CU SALU/Branch/SMEM units, and two 32-bank LDS partitions) before interpreting multi-wave overlap, while keeping `IssueRotation` off for gfx1151. These mechanisms are gated in the Phase 1 probe order above before advancing to the matmul and attention milestones.

## Overall progress

### Architecture and functional emulation

- Added gfx1151 / RDNA 3.5 architecture selection and wave32 launch support.
- Preserved the architecture-specific ALU split and implemented gfx1151 behavior in `amd/emu/gcn3`.
- Added semantic instruction dispatch so RDNA and legacy opcode-number collisions do not silently select the wrong GCN operation.
- Added the FP16, packed, VOPD, WMMA, scalar, LDS, FLAT, and scratch behavior required by the current Feather and probe kernels.
- Propagated launch wave size through the functional command processor so gfx1151 workgroups are formed from wave32 wavefronts.
- Made unsupported scratch-relevant instructions fail explicitly instead of silently under-allocating scratch.
- Confirmed that every `mm_fp16_kernel` and `scaled_mm_kernel` specialization launched by the current matrices decodes. Unsupported instructions fail closed.

### Functional correctness

- Completed raw-hardware comparison for the FP16 matrix multiplication milestone:
  - 15 autotune tiles from `feather_ops/tiles.py`
  - one specialization per tile, derived from the shape, A-WSGR, B-prefetch, and tail-free conditions
  - checker inputs with and without bias
  - 30 bit-for-bit hardware comparisons
- Completed raw-hardware comparison for the mixed-precision extension:
  - 31 autotune tiles
  - E4M3 and E5M2 inputs
  - BF16 and FP16 outputs
  - no-scale/no-bias and scale+bias modes
  - 248 bit-for-bit hardware comparisons
- Completed functional hardware checks for every current microkernel. Emulator checks cover the placement and load-use probes. The WMMA and load/WMMA harnesses now enable their own verifier and have passed small output checks. See the individual microkernel plans for the exercised parameter matrices.

Functional correctness is now the regression baseline. Timing changes must not weaken it.

### WGP and occupancy model

- Represented gfx1151 timing CUs as logical WGPs with four SIMD32 units.
- Added architecture-aware SIMD allocation order.
- Added RDNA 3.5 SGPR, VGPR, LDS, barrier, and workgroup residency rules.
- Modeled the single-wave barrier bypass, the 64 KiB per-workgroup LDS limit, and CU-mode workgroup confinement to one 64 KiB LDS half and SIMD 0/2 or 1/3 pair, with two-SIMD CU-mode wave slots in `HW_ID1`.
- Exposed architecture and allocation properties through dispatcher/resource views.

### Timing model foundation

- Added a flat, serializable `cu.Spec` extension for architecture type, wave size, allocation granularities, and the RDNA 3.5 LDS and barrier limits.
- Selected CU geometry per architecture with `cu.SpecForArchitecture`.
- Added a gfx1151 platform that models one logical timing CU per WGP.
- Added name-based scheduler execution for `s_waitcnt_depctr`, `s_clause`, `s_delay_alu`, `s_setprio`, and `buffer_gl0_inv`, including clause locking and user priority.
- Added EXEC, SCC, and VCC hazards to the scoreboard, RDNA3.5 result latencies, and the asynchronous WMMA/VALU pipe model. The earlier 32-cycle WMMA occupancy is removed.
- Added wave32 EXEC masking, scratch allocation and execution, narrow-load writeback, and wide buffer-access coalescing.
- Added the RDNA 3.5 two-partition banked LDS unit (`1R/1W` phase ports, fixed two-level two-CU load/store queues, Wave64 credit return and paired return bus, 1-cycle `s_waitcnt` return visibility, shared `d16`/`d16_hi` semantics, unified per-wave Stage-1 `VA_VDST`/`VM_VSRC` interlocks), shared 1-arrival/cycle WGP barrier controller with simultaneous wake, IFETCH-redirect serialization, ISA §5.7 `s_delay_alu` branch-target rule, 5-cycle SALU SGPR forwarding to branch, LDS metrics, VOPD operand scoreboarding, and scalar-ALU waits for RDNA 3.5 VCC/EXEC conditional branches (closed in `lds-fragment-probe.md`).
- Added the shared 8-entry VALU/WMMA post-issue FIFO (`5` execution + `3` staging), two-stage `s_delay_alu VALU_DEP_*` release with per-wave 4-entry tracker saturation, `33/34`-cycle WMMA cadence, 1-cycle `VALU -> WMMA` switch turnaround, in-pipe `WMMA -> VALU`/`WMMA` VGPR RAW bypass, staging-slot-owner SALU backpressure, and priority-preserving `[Start+8, Start+13)` same-SIMD VGPR-port arbitration (closed in `wmma-hazard-and-vgpr-probe.md`).
- Added the RDNA 3.5 VMEM front-end and port/tracker model (`rdna35vmem.go`): per-wave 6-bit `vmcnt`/`vscnt = 63` Stage-1 cap, per-SIMD 8-entry VMEM FIFO (`issue_wait_vmem` and `s_getreg_b32` drain), per-CU SQ->TA command/data bus (`1` cy SAddr load, `2` cy 64-bit VGPR-pair load, `1+dwords` store), 48-entry per-CU TA queue, 8-way 32 KiB L0V (`4` lines/cy, `320` in-flight line slots), per-CU `128 B/cy` TD return bus (`1/2/4` cy for `b32`/`b64`/`b128`), `8 KiB` store buffer + `32 B/cy` TCP-to-GL2 store bus + `VMemStoreAckLatency = 175`, per-wave `VA_VDST = 16` / `VM_VSRC = 6 + BusCycles` interlocks, `Scoreboard.VCCFromVALU` carry forwarding, RDNA 3.5 `GLOBAL_*` `SAddr == 0` (`s[0:1]`) support, and read-only `VMemMetrics.*` counters (closed in `vmem-burst-port-probe.md`).
- Added combined VMEM+LDS+WMMA staging mechanisms: single-ported 32-bank LDS SRAM array per 64 KiB partition (one `{read, write}` bank round per cycle), post-FIFO queued VALU `VA_VDST` deadline (`execCycle + valuToDSIssueCycles`), shared per-SIMD MEM/LDS issue port + shared per-CU SQ->TA/LDS operand bus + same-wave `VMEM -> LDS` drain (`EndCycle + 6`), `s_clause` per-CU operand-bus burst ownership, `s_sleep` wait attribution (`WavefrontState.sleep_wait`), and RDNA 3.5 `s_bitset{0,1}_b{32,64}` / `s_bitcmp{0,1}_b{32,64}` scalar ops (closed in `load-wmma-dualwave-scheduler.md`).
- Replaced the flat post-L0V placeholder with the calibrated 5-tier multi-clock gfx1151 memory hierarchy (`L0V` -> `GL1` -> `GL2` -> `MALL` -> `LPDDR5X`), `wnacache` byte-valid subline write-allocate (zero RFO), `lineadapter` dirty-sector beats and full-duplex R/W channels, `fairconn` fair xbars, `L0S` + `SALU <-> SMEM` hazards, `buffer_gl0_inv`, cached `scratch_*`, and `64 B` sector-based store bus + `waveHasPendingBusWAR` (closed in `cache-hierarchy-bw-probe.md`).
- Added dual-clock CP/MEC launch/completion and 2-SE SPI wave pacing, balanced SIMD allocation, `s_sendmsg(MSG_DEALLOC_VGPRS)` early VGPR release, native 2B `ds_store_b16`/`d16_hi` + quad-paired `ds_load_b128/b96`, separate parallel `TRANS32` pipe, half-rate SALU/SFPU/64b-VALU, `v_cmpx_*` decode/emu and EXEC hazards, `ExeUnitSpecial` non-LFSR arbitration, SMEM `s_clause`, physical 4-bank `{A},{B},{C,C+1}` WMMA cadence, and RDNA 3.5 interlock fixes (closed in `launch-epilogue-valu-probe.md`).
- Added `FeatherAttn` bf16 D128 forward decode/emulation support (`v_wmma_f32_16x16x16_bf16`, `global_store_d16_hi_b16`, `v_permlane16`/`x16_b32`, `v_readlane_b32`, `v_exp_f16`, `v_max3_f32`, `v_xad_u32`, IEEE `amdMaxF32`/`amdMinF32`, `operationWave.LaneCount()`) and silicon-backed `TRANS32 <-> WMMA` serialization with free `VALU` overlap, behind-WMMA `VALU -> VALU` RAW `PipeEnd`, `v_readlane_b32 -> VALU` `SGPRFromVALU` RAW + post-FIFO `VA_SDST`, and BF16 literal-`0` `Src2` bank-conflict accounting (closed in `attn-pipe-probe.md`).
- Added wavefront-state, front-end, scheduler-population, LDS-metric, and VMEM-metric diagnostics plus a recorded per-CU specification.
- Sped up the centralized 9-probe timing gate suite to `~2.7 min` on 32 cores via parallel binary builds, a single global longest-first worker pool, and compact deterministic model repeat pairs (see `amd/tests/deterministic/gfx1151/timing_gates/README.md`).
- Implemented mechanisms and platform configuration are summarized in `timing-infrastructure.md`.

### Hardware observability on gfx1151

- rocprofv3 exposes gfx1151 counters for stall reasons, instruction mix, occupancy, TCP/GL1/GL2/GCEA traffic, and LDS bank conflicts. Some are nondeterministic or emulated, and some use quad-cycle units. Use them as relative evidence and cross-check with traces.
- ATT/SQTT and PC sampling (both `host_trap` and `stochastic`) work on gfx1151 on the local `~/rocm-systems/` stack (details in `~/rocm-systems/thread_tracing_gfx1151_plan.md`, `~/rocm-systems/pc_sampling_gfx1151_plan_*.md`, and `profiler-tooling-issues.md`).
- ATT has 4-shader-cycle packet timestamp quantization and omits `s_delay_alu`. 1 MiB captures no longer hit the earlier `790 KiB / ~250 us` buffer-full gap. Use ATT qualitatively to confirm structural mechanics, not to fit 1-cycle constants. Drive cycle calibration from fixed-clock dispatch-windowed `rocprofv3` PMCs and `HW_REG_SHADER_CYCLES` repeat slopes.
- RGP supports RDNA3.5 counter collection on recent drivers, UMR can dump active wave state, and Infinity Fabric `DATA_BW` counters can expose MALL/CS traffic once mapped.
- These tools validate the model. They do not replace it. The model must represent the internal state that the counters only aggregate, and it must reproduce intermediate counters and traces, not just total runtime.
- Measurement hygiene on this APU: before running any GPU benchmark or profiler capture, verify that the GPU is completely idle (`/sys/class/drm/card0/device/gpu_busy_percent` `<= 2`, idle `/sys/class/drm/card0/device/pp_dpm_sclk` around `600 MHz` before locking clocks, and no concurrent ROCm/compute jobs on `/dev/kfd`). If any external workload is using the GPU, stop immediately and ask the user to confirm, because shared WGPs, 2 MiB GL2, 32 MiB MALL, and LPDDR5X bandwidth severely distort cycle slopes. rocprofv3 warns that `power_dpm_force_performance_level` is `auto` and asks for `profile_standard` (`amd-smi set --perf-level STABLE_STD`) for stable counters.
- For repeatable benchmark runs, use the fixed-clock wrapper `amd/tests/deterministic/gfx1151/gpu_clock.sh run --target <MHz> -- <benchmark>` (setup in `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`): it pins SCLK (`600..2600 MHz`), refuses `2900 MHz`, and restores dynamic mode on exit. Clock policy (`1500 MHz` vs `2500 MHz`): `gpu_clock.sh` pins SCLK only while FCLK (`400-2000 MHz`) and LPDDR5X UCLK (`400/800/1000 MHz`) remain on independent clock domains.
  - Pure SCLK-domain microkernels (`wmma_dualwave_scheduler`, `issue_scale_probe`, `lds_fragment_probe`, L0V/GL1/GL2 hits): cycle slopes (`SQ_*_CYCLES`) are SCLK-invariant. Existing `1500 MHz` baselines remain valid and `2500 MHz` is equally valid.
  - Memory-coupled and full-kernel probes (`load-wmma-dualwave-scheduler`, `cache-hierarchy-bw-probe`, `mm_fp16`, `scaled_mm`, `FeatherAttn`): prefer `2500 MHz` once `mgpusim` models explicit SCLK (`2.5 GHz`) vs FCLK/UCLK domains. `2500 MHz` is the safe, zero-throttle `92-106 W` sustained target matching `~/ComfyUI-FeatherOps` and `~/torch-ggml-ops`.
  - Between `1500` and `2500 MHz`, off-SCLK MALL/LPDDR5X latency and bandwidth shift by `1.67x` in shader cycles (`~245 ns` MALL is `367` cycles at `1500 MHz` vs `~612` at `2500 MHz`. Roofline ridge moves from `120` to `200 FLOP/byte`), so `2500 MHz` matches sustained compute-vs-memory overlap. The `1500` + `2500 MHz` load-use two-point check algebraically decomposes SCLK cycles ($C_{\text{SCLK}}$) from fixed-nanosecond off-SCLK latency ($T_{\text{ns}}$).
  - ATT (`--att`) captures: keep `1500 MHz`. Because VRAM write bandwidth is fixed in GB/s while ATT generates trace tokens proportional to SCLK instruction rate, `1500 MHz` cuts token pressure by `40%` and significantly reduces `SQ_STALL_EN` / token-FIFO backpressure stalls.
- ATT traces the first dispatch of a kernel, which is cold, so trace a warm dispatch with `--kernel-iteration-range`. Long traces can contain context-switch save/restore packets (`SQ_WAVES_SAVED`/`SQ_WAVES_RESTORED`), and the Infinity Fabric clock drops when few requests are outstanding, so unloaded latency measurements do not represent loaded kernels. Always record `amd-smi metric --clock` (SCLK/UCLK/FCLK) on memory-heavy runs and prefer GPU cycle counters over wall time for short kernels.

### Known functional limitations

- Functional `s_getreg_b32` still does not model architectural cycle counters.
- Load-use functional tests therefore verify checksums and arithmetic sinks, not non-zero cycle values.
- Placement functional tests now receive simulated `HW_ID1` values derived from the workgroup, wave index, and SIMD allocation order. The first wave of WGP 0 is legitimately zero. The timing dispatcher fills `HW_ID1` from the actual SIMD allocation and per-CU topology. These are deterministic model values, not physical hardware placement IDs. `HW_ID2` reports queue/pipeline identity and remains zero because no queue model exists yet.
- The WMMA and load/WMMA probe harnesses now call their own verifier, so the reported functional checks exercise the output path. The larger parameter matrix is still being rerun.
- These are known model gaps, not unverified computational output paths.

## Testing

Run commands from the repository root.

### Build and unit tests

```bash
go install go.uber.org/mock/mockgen@v0.6.0
go generate ./...
go build ./...
go test ./amd/insts ./amd/emu/gcn3 \
  ./amd/samples/runner/emusystem/emugpu \
  ./amd/tests/deterministic/gfx1151/...
ginkgo -r --skip-package=mccl,internal/architecture,amd/tests/pagemigration
golangci-lint run ./... --timeout=10m
```

Generated mocks are intentionally ignored by Git. Regenerate them with `go generate ./...`, then run the repository-wide tests and lint directly.

### Feather correctness gate

Fast representative checks:

```bash
./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored
```

Full hardware-oracle matrices:

```bash
./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 full
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm full
```

`run_matrix.sh` builds a hardware oracle, launches the exact compiled Feather specialization on the Radeon 8060S, saves its raw output, and requires the functional emulator to match that output. The local CPU-reference `-verify` path remains useful for development, but it is not a substitute for the hardware matrix.

### Microkernel correctness and timing gates

Each microkernel document contains its hardware build command, a small hardware correctness run, and the matching functional-emulator run. Run the relevant microkernel matrix whenever its instructions, launch path, arithmetic, memory behavior, or verification code changes.

The centralized timing gate runner builds the current model sweeps and compares them against tracked reference baselines under `amd/tests/deterministic/gfx1151/timing_gates/references/`. Required validation does not use external temporary directories:

```bash
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --jobs 32
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes lds,wmma,load-use,issue-scale,wmma-hazard,vmem-burst,load-wmma,cache-hierarchy-bw,launch-epilogue-valu --jobs 32
```

### Timing diagnostics

The existing timing baseline runner remains available for future calibration work:

```bash
./amd/tests/deterministic/gfx1151/run_timing_probe.sh mm_fp16 /tmp/gfx1151-mm-fp16-probe
./amd/tests/deterministic/gfx1151/run_timing_probe.sh scaled_mm /tmp/gfx1151-scaled-mm-probe
```

It records raw SQLite metrics plus wavefront-state, front-end, scheduler-population, per-CU specification, and launch summaries. These runs are the starting point for counter-parity work, not calibration evidence by themselves. Record rocprofv3 PMCs and ATT traces for the same kernels and compare the simulator's issue, wait, cache, LDS, and queue counters against them before trusting a timing change.

## Roadmap

- Phase 1 (complete): replaced all single-WGP and off-WGP gfx1151 placeholders with structural models backed by silicon measurements across all nine tracked timing gates (`placement-probe.md` through `launch-epilogue-valu-probe.md`).
- Phase 2 (complete): validated Feather `mm_fp16` with counter-level parity, multi-clock scaling, `WGSelection` + two-point `K` reduction methodology, and a tracked `mm-fp16` timing gate (`mm-fp16-validation.md`), preserving all Feather hardware matrices and all nine Phase 1 gates.
- Phase 3 (in progress): `FeatherAttn` bf16 D128 forward decode/emulation closure and `attn-pipe-probe.md` pre-validation are complete (`11/11` tracked timing gates passing). Next is validating `FeatherAttn` bf16 D128 forward optimization decisions against silicon (with `scaled_mm`, FP8 attention, and backward attention deferred to subsequent milestones).

## References

Local references:
- `~/rdna35-isa-markdown/`
- `~/amd-llvm-project/`
- emitted gfx1151 ISA from the compiler on this machine
- direct hardware output and targeted hardware probes
- `timing-model-evidence.md`: source map, hardware table, profiler limitations, and gfx942-vs-gfx1151 differences
- Benchmark clock setup and passwordless sudo: `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`
- FeatherAttn bf16 D128 forward plan: `~/feather-attn/docs/feather_attn_gfx1151_fwd_tensile_plan.md` (attention-shaped LDS/VMEM/VALU evidence and probes)

External references:
- AMD GPU specifications: https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
- AMD ROCm Optimization Guide, Understanding GPU performance: https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/conceptual/introduction/understand.html
- ROCm Compute Profiler RDNA3/gfx1151: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/7.13.0-preview/conceptual/rdna/rdna-performance-model.html
- ROCprofiler-SDK thread trace/ATT: https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.2.0/how-to/using-thread-trace.html
- Radeon GPU Profiler: https://gpuopen.com/rgp/
- UMR wave status: https://umr.readthedocs.io/en/main/wave_status.html
- AMD Matrix Instruction Calculator: https://github.com/RadeonOpenCompute/amd_matrix_instruction_calculator
- NaviSim: https://sarchlab.org/navisim_pact_2022.pdf
- MGPUSim: https://sarchlab.org/mgpusim-isca2019.pdf
- Chips and Cheese Strix Halo memory subsystem: https://chipsandcheese.com/p/strix-halos-memory-subsystem-tackling
- Chips and Cheese Infinity Cache evaluation: https://chipsandcheese.com/p/evaluating-the-infinity-cache-in
- shisa-ai gfx1151 roofline: https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/ROOFLINE-gfx1151.md

Prefer focused reproducers and explicit decode failures over speculative instruction semantics or silent legacy fallthrough.
