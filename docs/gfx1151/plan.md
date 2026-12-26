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

Current microkernel plans, ordered from the fewest timing-model assumptions to the most dependent combined behavior:
- `placement-probe.md`: Complete 4/8-wave and CU/WGP placement matrix. Serves as the placement regression baseline.
- `wmma-dualwave-scheduler.md`: Complete 54-cell register-only WMMA/VALU/VOPD steady-state baseline across `1` and `4` waves/SIMD. Serves as the compute regression gate under a single unified `-gpu gfx1151` model (`dSQ_BUSY_CYCLES <= 3.5%` and `2.0%` MAPE. Multi-wave `dSQ_WAVE_CYCLES <= 5.0%` and `2.5%` MAPE so genuine front-end/scalar fixes do not trigger compensating constant fitting).
- `load-use-delay-probe.md`: Complete. Single-WGP global load request/return, `SEG=GLOBAL` wait-counter rules, two per-CU VMEM ports and two 32 KiB/CU 4-way `SetMappingModulo` L0V caches (`WithL1VBankLatency(41)`, `VMemResultLatency = 0`, L2 bank latency `50`, post-L2 warm-MALL controller latency `239`), `dependent`/`independent` VALU hiding, `1..8`-wave burst/partial `vmcnt(K)` scaling, and Wave-X/Wave-Y per-CU return-ordering scope.
  - Fresh post-closure gates (`compare_load_use.py` exit `0`): 9-cell warm-MALL baseline `-1.65%..-0.85%` (tightened by ATT-proven quarter-rate 4-pass `v_mul_lo_u32`/`v_mad_u64_u32`), Study 1 L0V wait `71.00` vs `70.95-71.18` / zero steady-state misses (`0x03 ring=64` spill wait `125` vs `133`), Study 2 hiding curves, Study 3 bursts (`-2.49%..+1.91%`), Study 4 `GL2C_MISS`-verified per-CU blocking (`wait <= 1.56%`), and the ramped 1500/2500 MHz split (`L0V = 71 cyc + 0.0 ns`, `warm MALL = 301.6 cyc + 43.7 ns`, `64 MiB LPDDR5X = 286.4 cyc + 164.5 ns`) are closed. Diagnostic 8-wave `0xff` baseline is not gated. Deferred: exact GL1/GL2 spill + multi-clock domains (`cache-hierarchy-bw-probe.md`).
- `issue-scale-probe.md`: Complete. Unified `-gpu gfx1151` model with zero kernel-class switches passes `placement_probe`, 54/54 WMMA (`compare_pmc.py` exit `0`, MAPE `1.23%` busy / `0.90%` wave), all gated load-use cells (`compare_load_use.py` exit `0`), 100% of Studies 1-3 (`salu_indep/dep` `0x01..0xff`, `cmp_branch`, `branch_nottaken`, `getreg`, `s_delay_alu`, `smem_latency/burst4`, `clause`, `prio`, `sleep/wakeup`, `depctr`), all `fp128..fp8192` cycle and `fp4096`/`fp8192` fetch-wait gates, `fp65536-0x01`, and `fp65536-0xff` cycles/misses.
  - Landed hardware-backed mechanisms: ATT-derived 4-cycle quantum + uniform-reset per-SIMD 32-bit LFSR arbiter (replacing `HasWMMA`/`slot ^= 4`/sticky `UnitOwner`), 4-entry in-order per-SIMD SALU FIFO, quarter-rate 4-pass 32-bit int-mul/trans VALU (`dur=4`, 8-cycle latency), per-SIMD concurrent `hasPeerSMEMInFlight`, WMMA/VALU shared-credit fix, 64 B fetch blocks in a `4 x 64 B` IB with `S_SET_INST_PREFETCH_DISTANCE` retention, per-SIMD 4 KiB FIFO front buffer + serial 4-cycle taken-branch miss tag lookup + 4-SIMD/cycle InstMem reply drain, and modulo L1I set indexing. Explicitly documented deferrals: `fp3072-pf0-0x11` (`0.04` cyc outside `±1.50` inside `[10.08, 11.50, 11.79]` HW jitter) and `fp65536-0xff` `SQ_WAIT_IFETCH` (`178.5k` vs `156.5k..162.9k`, traced via ATT to the unmodeled two-level `GL1` 47-cyc odd-line prefetch + `GL2` 144-cyc even-line hit, deferred to `cache-hierarchy-bw-probe.md`).
- `lds-fragment-probe.md`: Complete. Fixed RDNA 3.5 `DS` opcode extraction (`OP[25:18]`, `GDS[17]`) and emulation. Replaced the legacy synchronous `LDSUnit` with a banked two-partition 32-bank-per-half model (8/16/32-lane phases, broadcast merge, conflict rounds, `28/14/7` unaligned penalties, per-wave return spacing, metrics) and modeled RDNA 3.5 `s_barrier` active/release/wake fanout, VCC/EXEC branch dependencies, WMMA/VOPD/LDS holdoffs, and CU-mode metadata/placement.
  - `compare_lds_fragment.py` passes `268` cycle cells, `573` PMC/metric checks, and all focused Study 2/4 gates (only documented residual: `s3_frag_ld_d1_p144_m33` `+7.21%` / `+4.06` cycles). CU-vs-WGP grid-40 and partition probes pass within `3.4%`. Synchronized barriers are within `2` cycles. Full placement/WMMA/load-use/issue-scale regressions show no new failures (issue-scale's `fp3072`/`fp65536` fetch-wait residuals remain its documented deferrals).
- `load-wmma-dualwave-scheduler.md`: Combined VMEM + LDS + WMMA overlap probe exercising active-load-wave scaling, global-to-VGPR-to-LDS-to-WMMA staging loops, and clause/priority/barrier/sleep-wakeup de-phasing once the isolated VMEM, scheduler, and LDS probes pass their gates.
- `cache-hierarchy-bw-probe.md`: Multi-WGP (`grid-x = 1..20`) memory-hierarchy and bandwidth probe isolating pointer-chase latency across L0V/GL1/GL2/MALL/LPDDR5X with `GLC`/`SLC`/`DLC` hints, 10-WGP-shared 256 KiB GL1 contention, `s_waitcnt_vscnt` store acknowledgement, 128 B line / 32 B sector coalescing, and 256 GB/s LPDDR5X saturation.
- `overload-latch-probe.md`: Diagnostic for phase-transition latching. Its synthetic load-only threshold did not reproduce in attention-shaped staging, so it is not a universal gate.

Profiler limitations and trustworthy measurements for the load/WMMA work are tracked in `profiler-tooling-issues.md`.

### Phase 2: FP16 matrix multiplication milestone

Use the Feather `mm_fp16` kernel family as the first realistic milestone. The emulator must:
- Decode every compiled specialization used by the test matrix.
- Match raw gfx1151 hardware output bit-for-bit.
- Reproduce the important occupancy, scheduling, fetch, LDS, VMEM, and WMMA behavior seen in representative tiles.
- Calibrate the LDS-fed WMMA fragment access path, the per-CU VMEM issue port and per-wave in-flight tracker, and WMMA/VALU issue scaling with waves before treating the matmul milestone as calibrated.
- Calibrate barrier/de-phasing and L2/MALL/LLC behavior needed by a persistent, LLC-aware tile order. The attention target's persistent grid and LLC grouping depend on them.
- Explain optimization-relevant trends, not merely fit one total-runtime number.

Large production GEMMs, such as high-workload square matrices, should be studied through representative tiles and focused stress cases before attempting routine full-size cycle-accurate simulation.

### Phase 3: More complicated kernels

After the FP16 milestone, generalize the model and validation method to kernels with additional data types, control flow, memory patterns, and scheduling interactions. The current Feather `scaled_mm` family is the first mixed-precision extension, but it is not the final scope of gfx1151 support.

New instructions and timing mechanisms should be added from evidence supplied by the next target workload rather than by silently falling back to legacy GCN behavior.

The first attention/multi-matmul target is the FeatherAttn bf16 D128 forward. It is not a larger GEMM: it runs two WMMA streams with an online softmax, reads fragments from LDS, stages K/V through VMEM, and is limited by LDS fragment bandwidth and non-WMMA issue slots, not arithmetic. It must wait for the Phase 2 gates: LDS-fed WMMA throughput, per-CU VMEM issue port and per-wave tracker, WMMA/VALU issue scaling, barrier/de-phasing, and L2/MALL/LLC behavior. The emulator should reproduce the direction and magnitude of those mechanisms, not just total runtime.

## Target platform

- GPU: Radeon 8060S, gfx1151 / RDNA 3.5
- Wave size: 32 lanes
- Hardware organization (AMD GPU specifications and RDNA 3.5 ISA. The model should use these values, not the current defaults):
  - 40 physical CUs, 20 WGPs, 2 shader arrays, 4 SIMD32 units per WGP
  - wave32 native. wave64 runs as two wave32 passes. 16 resident wave slots per SIMD
  - 768 KiB VGPR file per WGP (49,152 lane-dwords per SIMD, 1536 VGPRs per lane), 32 KiB SGPR file per WGP
  - 128 KiB LDS per WGP, 64 KiB maximum per work-group, 64 banks in two 32-bank partitions (one per SIMD pair)
  - 32 KiB L0 vector per CU (two per WGP), 16 KiB L0 scalar per WGP, 32 KiB L0 instruction per WGP, 256 KiB GL1 per shader array (shared by 10 WGPs), 2 MiB GL2, 32 MiB MALL
  - 256-bit LPDDR5X-8000, shared with the CPU
  - WMMA runs on the per-SIMD matrix/VALU hardware (32 dot2 passes per wave32 FP16/BF16 WMMA). ATT and `wmma-dualwave-scheduler.md` establish one-cycle issue into an eight-credit per-SIMD post-issue FIFO, ~33.33 aggregate cycles per WMMA, C-reuse forwarding for adjacent same-accumulator WMMAs, a 35-cycle non-C-reuse result latency, and +1 cycle on the next WMMA admission per interleaved VALU/VOPD instruction.
- Target frequency and power: 1.5 GHz base, 2.9 GHz boost. APU power modes and CPU/GPU sharing make clocks workload-dependent, so record clock/power telemetry or normalize to cycles.
- Current model caveat: see `timing-infrastructure.md` for the current logical-WGP scaffold and the remaining per-CU, LDS-partition, and cache-hierarchy placeholders.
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
- Added the RDNA 3.5 two-partition banked LDS model, LDS metrics, barrier active/release/wake timing, WMMA/VOPD/LDS issue holdoffs, and scalarALU-result waits for RDNA 3.5 VCC/EXEC conditional branches.
- Added wavefront-state, front-end, scheduler-population, and LDS-metric diagnostics plus a recorded per-CU specification.
- Dropped the branch's probe-fitted VMEM, peer-wave, and load-use constants. They pinned mechanisms that the upstream timing model replaced.
- The implemented mechanisms, enabled scoreboard/WMMA paths, and remaining structural placeholders are detailed in `timing-infrastructure.md`.

### Hardware observability on gfx1151

- rocprofv3 exposes gfx1151 counters for stall reasons, instruction mix, occupancy, TCP/GL1/GL2/GCEA traffic, and LDS bank conflicts. Some are nondeterministic or emulated, and some use quad-cycle units. Use them as relative evidence and cross-check with traces.
- ATT/SQTT and PC sampling (both `host_trap` and `stochastic`) are working on gfx1151 on the local `~/rocm-systems/` stack (see `~/rocm-systems/thread_tracing_gfx1151_plan.md`, `~/rocm-systems/pc_sampling_gfx1151_plan_*.md`, and `profiler-tooling-issues.md`): ATT has 4-shader-cycle packet timestamp quantization and omits `s_delay_alu` (1 MiB captures no longer hit the earlier `790 KiB / ~250 us` buffer-full gap). Use ATT qualitatively to confirm structural mechanics, never to fit 1-cycle constants. Drive cycle calibration from fixed-clock dispatch-windowed `rocprofv3` PMCs and `HW_REG_SHADER_CYCLES` repeat slopes. RGP supports RDNA3.5 counter collection on recent drivers, UMR can dump active wave state, and Infinity Fabric `DATA_BW` counters can expose MALL/CS traffic once mapped.
- These tools validate the model. They do not replace it. The model must represent the internal state that the counters only aggregate, and it must reproduce intermediate counters and traces, not just total runtime.
- Measurement hygiene on this APU: before running any GPU benchmark or profiler capture, verify that the GPU is completely idle (`/sys/class/drm/card0/device/gpu_busy_percent` `<= 2`, idle `/sys/class/drm/card0/device/pp_dpm_sclk` around `600 MHz` before locking clocks, and no concurrent ROCm/compute jobs on `/dev/kfd`). If any external workload is using the GPU, stop immediately and ask the user to confirm, because shared WGPs, 2 MiB GL2, 32 MiB MALL, and LPDDR5X bandwidth severely distort cycle slopes. rocprofv3 warns that `power_dpm_force_performance_level` is `auto` and asks for `profile_standard` (`amd-smi set --perf-level STABLE_STD`) for stable counters.
- For repeatable benchmark runs, use the fixed-clock wrapper `amd/tests/deterministic/gfx1151/gpu_clock.sh run --target <MHz> -- <benchmark>` (setup in `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`): it pins SCLK (`600..2600 MHz`), refuses `2900 MHz`, and restores dynamic mode on exit. Clock policy (`1500 MHz` vs `2500 MHz`): `gpu_clock.sh` pins SCLK only while FCLK (`400-2000 MHz`) and LPDDR5X UCLK (`400/800/1000 MHz`) remain on independent clock domains.
  - Pure SCLK-domain microkernels (`wmma_dualwave_scheduler`, `issue_scale_probe`, `lds_fragment_probe`, L0V/GL1/GL2 hits): cycle slopes (`SQ_*_CYCLES`) are SCLK-invariant. Existing `1500 MHz` baselines remain valid and `2500 MHz` is equally valid.
  - Memory-coupled and full-kernel probes (`load-wmma-dualwave-scheduler`, `cache-hierarchy-bw-probe`, `mm_fp16`, `scaled_mm`, `FeatherAttn`): prefer `2500 MHz` (the safe, zero-throttle `92-106 W` sustained target matching `~/ComfyUI-FeatherOps` and `~/torch-ggml-ops`) once `mgpusim` models explicit SCLK (`2.5 GHz`) vs FCLK/UCLK clock domains. Between `1500` and `2500 MHz`, off-SCLK MALL/LPDDR5X latency and bandwidth shift by `1.67x` in shader cycles (e.g. `~245 ns` MALL is `367` cycles at `1500 MHz` vs `~612` cycles at `2500 MHz`. Roofline ridge shifts from `120` to `200 FLOP/byte`), so `2500 MHz` matches real sustained compute-vs-memory overlap. Finish the current `load-use-delay-probe` sweep at `1500 MHz` for continuity and record a `1500` + `2500 MHz` two-point check to algebraically decompose SCLK cycles ($C_{\text{SCLK}}$) from fixed-nanosecond off-SCLK latency ($T_{\text{ns}}$).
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

### Microkernel correctness

Each microkernel plan contains its hardware build command, a small hardware correctness run, and the matching functional-emulator run. Run the relevant microkernel matrix whenever its instructions, launch path, arithmetic, memory behavior, or verification code changes.

### Timing diagnostics

The existing timing baseline runner remains available for future calibration work:

```bash
./amd/tests/deterministic/gfx1151/run_timing_probe.sh mm_fp16 /tmp/gfx1151-mm-fp16-probe
./amd/tests/deterministic/gfx1151/run_timing_probe.sh scaled_mm /tmp/gfx1151-scaled-mm-probe
```

It records raw SQLite metrics plus wavefront-state, front-end, scheduler-population, per-CU specification, and launch summaries. These runs are the starting point for counter-parity work, not calibration evidence by themselves. Record rocprofv3 PMCs and ATT traces for the same kernels and compare the simulator's issue, wait, cache, LDS, and queue counters against them before trusting a timing change.

## Roadmap

- Build the observability and counter-parity harness first. Record rocprof PMCs, ATT traces, RGP captures, UMR wave dumps, clock/power telemetry, and fabric `DATA_BW` counters. Make the simulator emit counters with the same semantics and compare them on isolated microkernels.
- Replace the remaining gfx1151 placeholders with structural models in the Phase 1 probe order: per-CU VMEM ports and 32 KiB/CU L0V caches plus per-wave/shared-queue VMEM completion (`load-use-delay-probe.md`), two-CU SALU/Branch/SMEM scaling, `depctr` forwarding, clauses/priority/sleep-wakeup, and L0I prefetch (`issue-scale-probe.md`), the two-partition 64-bank LDS, WMMA fragment lane duplication/pitch, and barriers (`lds-fragment-probe.md`), combined VMEM+LDS+WMMA staging overlap (`load-wmma-dualwave-scheduler.md`), and multi-WGP 256 KiB GL1, 2 MiB GL2, 32 MiB MALL, GCEA/SARB, and LPDDR5X bandwidth (`cache-hierarchy-bw-probe.md`).
- Preserve the functional and calibrated-microkernel baselines. Keep all Feather hardware matrices, microkernel correctness matrices, and previously passed timing gates (`placement-probe.md`, `wmma-dualwave-scheduler.md`, and each newly closed probe) passing as the model evolves.
- Complete the FP16 matrix multiplication milestone with counter-level agreement. Before attention, close the LDS-fed WMMA, VMEM port/tracker, WMMA/VALU scaling, barrier/de-phasing, and L2/MALL/LLC gates.
- Add the attention/multi-matmul milestone after the external matmul milestone: FeatherAttn bf16 D128 forward and then more complicated kernels. Validate the gated mechanisms with counters and ATT traces as well as total time.
- Validate optimization decisions. Use the model to predict the direction and approximate magnitude of real kernel changes, then confirm those predictions on hardware and in ATT/RGP traces.
- Generalize beyond the milestone. Extend the same evidence-driven process to `scaled_mm`, attention, and then more complicated gfx1151 kernels with different data types, memory systems, and scheduling behavior.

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
