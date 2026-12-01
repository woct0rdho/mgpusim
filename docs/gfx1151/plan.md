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

## Development Strategy

The work proceeds in increasing levels of complexity.

### Phase 1: Focused microkernels

Use small kernels that isolate one hardware property at a time. Each probe must first be functionally correct on both hardware and the emulator. Hardware measurements then become calibration targets for the timing model.

Current microkernel plans, ordered from the fewest timing-model assumptions to the most dependent combined behavior:
- `placement-probe.md`: The 4/8-wave and CU/WGP matrix is complete and is the placement regression baseline.
- `wmma-dualwave-scheduler.md`: WMMA baseline. All 54 steady-state cells (16 base, 10 Study 1, and 28 Study 2 VALU/VOPD ratio cells across `K=0..32` at 1 and 4 waves/SIMD) pass `compare_pmc.py`: deterministic instruction and wave deltas are exact, `SQ_BUSY_CYCLES` slopes are within 2.02% across all 54 cells (`SQ_WAVE_CYCLES` within 3.17%, 53/54 within 2.59%), total Stage-1 + Stage-2 ALU wait matches hardware within 3.06%, and fetch wait is 5.0 versus 4.9-5.4 cycles across loops up to three 128 B lines.
- `load-use-delay-probe.md`: global load completion. The initial 9-cell 1/2/4-wave slope gate passes within 2.25%. Measured L2/MALL-resident `vmcnt` wait is ~366 cycles and `vdst` wait is 8. The model has a calibrated `VMemResultLatency` and the corrected `s_waitcnt_depctr` latency.
  - The 8-wave high-depth cells are diagnostic until the shared return/port path is modeled.
  - Two per-CU-half in-order VMEM return queues, SOPK wait decoding, a separate store counter, and a 32 KiB WGP L1V are now implemented. The queue alone does not remove the high-depth residual.
  - Burst loads and partial `vmcnt` waits are implemented. They show no hard per-wave knee through 16 outstanding loads. The tail drains almost together.
  - The model overpredicts high-depth overlap. Separate compile-time consumer kernels isolate the residual: with no consumer VALU, eight-wave/16-load is 30.1 hardware versus 62.8 model cycles/load. The error is dominated by scalar/special issue under two waves per SIMD, not VALU or VMEM capacity. The larger-L1 diagnostic and the cache bins follow. The first DRAM bin is measured at 790.3 hardware versus 631.3 model cycles/load. It is not gated yet.
- `issue-scale-probe.md`: proposed scheduler issue diagnostic. It isolates SALU, special, branch, and VALU issue scaling at 1-8 waves. Run it before attributing the load/WMMA residual to VMEM.
- `load-wmma-dualwave-scheduler.md`: overlap baseline. Extend with LDS-fed WMMA fragments, the per-CU VMEM issue port, barrier/de-phasing, priority, clause, and `s_sleep`/`s_wakeup` variants.
- `overload-latch-probe.md`: diagnostic for phase-transition latching. Its synthetic load-only threshold did not reproduce in attention-shaped staging, so it is not a universal gate.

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

## Target Platform

- GPU: Radeon 8060S, gfx1151 / RDNA 3.5
- Wave size: 32 lanes
- Hardware organization (AMD GPU specifications and RDNA 3.5 ISA. The model should use these values, not the current defaults):
  - 40 physical CUs, 20 WGPs, 2 shader arrays, 4 SIMD32 units per WGP
  - wave32 native. wave64 runs as two wave32 passes. 16 resident wave slots per SIMD
  - 768 KiB VGPR file per WGP (49,152 lane-dwords per SIMD, 1536 VGPRs per lane), 32 KiB SGPR file per WGP
  - 128 KiB LDS per WGP, 64 KiB maximum per work-group, 64 banks in two 32-bank partitions (one per SIMD pair)
  - 32 KiB L0 vector, 16 KiB L0 scalar, 32 KiB L0 instruction, 256 KiB GL1 per shader array, 2 MiB GL2, 32 MiB MALL
  - 256-bit LPDDR5X-8000, shared with the CPU
  - WMMA runs on the per-SIMD matrix/VALU hardware (32 dot2 passes per wave32 FP16/BF16 WMMA). ATT shows one-cycle issue into a ~4-entry per-SIMD post-issue FIFO, ~32.8-33.6 aggregate cycles per WMMA from eight down to one wave per SIMD, C-reuse forwarding for adjacent same-accumulator WMMAs, and a five-cycle ordinary VALU result latency. Independent-accumulator and VALU/VOPD co-execution behavior are still being calibrated.
- Target frequency and power: 1.5 GHz base, 2.9 GHz boost. APU power modes and CPU/GPU sharing make clocks workload-dependent, so record clock/power telemetry or normalize to cycles.
- Current model caveat: the timing platform represents the 20 WGPs as 20 one-CU shader arrays. It currently uses a 2 MiB L2 with 128 B lines but an ideal 100-cycle DRAM, no MALL, no explicit 256 KiB GL1, a 32 KiB/20-cycle L1V for the logical WGP, no per-CU VMEM issue port or per-wave in-flight tracker, and no scoreboard, block-fetch, prefetch, or issue configuration for gfx1151. Those values are placeholders, not hardware calibration.
- Primary FP16 milestone source:
  - `~/feather-ops/csrc/hip_kernel_fp16.cu`
- Initial mixed-precision extension:
  - `~/feather-ops/csrc/hip_kernel.cu`

Hardware behavior measured on this machine is the source of truth when documentation, compiler descriptions, profiler output, and observed execution disagree.

## Timing-Model Strategy

The purpose of the timing model is to expose mechanisms that rocprof, RGP, and ATT cannot fully observe: per-cycle scheduler arbitration, operand-bank and VGPR-port conflicts, MSHR and queue occupancy, MALL and coherent-station state, GCEA/SARB arbitration, hidden structural stalls, and counterfactuals that hardware cannot run. rocprof already has good gfx1151 coverage. ATT is trace-only on gfx1151 but explicitly validated there. Use those tools as constraints and validation, not as the model.

Build the model in this order:
- Establish counter parity: make the simulator emit the same observable quantities as hardware (issue counts by type, wait reasons, cache hit/miss, LDS conflicts, queue stalls) and compare them on isolated microkernels.
- Model the structural pipeline: wave issue and arbitration, VOPD pairing and VGPR-bank constraints, clauses, delay_alu, depctr, scoreboards, VALU classes, WMMA dependencies, and the two-partition LDS.
- Model the staging path explicitly: per-CU VMEM issue port, per-wave in-flight tracker, counted waits, LDS fragment access shape, lane duplication, pitch, and barrier/de-phasing.
- Model the memory hierarchy explicitly: L0V/L0S/L0I, GL1, GL2, MALL at the coherent stations, GCEA/SARB, LPDDR5X, MSHRs and queues, cache policies, write-combining, atomics, and CPU coherency probes.
- Model interaction: compute-load overlap, WMMA/load overlap, fetch pressure, barriers, wave lifetime, and clock/power state. Compute-load overlap includes the shared, in-order VMEM completion queue across waves that RDNA 3.5 inherited from RDNA 3 (RDNA 4 removed it): a wave's `s_waitcnt vmcnt` waits behind earlier requests of other waves. Treat the completion queue as a mechanism to test per shape rather than a global threshold.
- Validate on held-out Feather and microkernel matrices. A total-time match with wrong counters is not a pass.

Attention-shaped evidence shifts the priority toward the VMEM port and per-wave tracker, LDS fragment access shape, and WMMA/VALU wave scaling. `IssueRotation` should stay off for gfx1151. The logical WGP model now has two scalar issue pipelines, but still one branch unit and one VMEM transaction/return path. The remaining per-CU issue and memory paths must be separated before interpreting two-wave-per-SIMD results. These become gating items for the matmul milestone and prerequisites for attention.

The current platform is a scaffold: it uses a 2 MB L2, an ideal 100-cycle DRAM with no MALL, no explicit 256 KB per-shader-array GL1, a default 16 KB/20-cycle L1V, and does not enable the register scoreboard, block fetch, prefetch, issue rotation, or issue overlap for gfx1151. Those structural gaps dominate compute-load overlap and must be fixed before parameter fitting.

## Overall Progress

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
- Modeled the single-wave barrier bypass and the 64 KiB per-workgroup LDS limit.
- Exposed architecture and allocation properties through dispatcher/resource views.

### Timing-model foundation

- Added a flat, serializable `cu.Spec` extension for architecture type, wave size, allocation granularities, and the RDNA 3.5 LDS and barrier limits.
- Selected CU geometry per architecture with `cu.SpecForArchitecture`.
- Added a gfx1151 platform that models one logical timing CU per WGP.
- Added name-based scheduler execution for `s_waitcnt_depctr`, `s_clause`, `s_delay_alu`, `s_setprio`, and `buffer_gl0_inv`, including clause locking and user priority.
- Added EXEC, SCC, and VCC hazards to the scoreboard, RDNA3.5 result latencies, and the asynchronous WMMA/VALU pipe model. The earlier 32-cycle WMMA occupancy is removed.
- Added wave32 EXEC masking, scratch allocation and execution, narrow-load writeback, and wide buffer-access coalescing.
- Added wavefront-state, front-end, and scheduler-population diagnostics plus a recorded per-CU specification.
- Dropped the branch's probe-fitted VMEM, peer-wave, and load-use constants. They pinned mechanisms that the upstream timing model replaced.
- The current gfx1151 platform remains a structural scaffold, not a calibrated model. It does not yet model MALL or coherent stations, the 256 KiB per-shader-array GL1, the 32 KiB L0 vector, MSHR and queue occupancy, GCEA/SARB arbitration, or CPU coherency probes. It also leaves the L1V at a 32 KiB/20-cycle WGP placeholder and the DRAM at an ideal 100-cycle latency, and does not enable the register scoreboard, block fetch, prefetch, issue rotation, or issue overlap for gfx1151.

The implemented mechanisms and their calibration boundary are described in `timing-infrastructure.md`. These mechanisms provide a calibration framework, but they do not yet establish precise cycle accuracy. Precise timing calibration remains a separate task.

### Hardware observability on gfx1151

- rocprofv3 exposes gfx1151 counters for stall reasons, instruction mix, occupancy, TCP/GL1/GL2/GCEA traffic, and LDS bank conflicts. Some are nondeterministic or emulated, and some use quad-cycle units. Use them as relative evidence and cross-check with traces.
- ATT/SQTT is trace-only on gfx1151 but explicitly validated there. It provides near-cycle-accurate instruction tracing, exact wave execution paths, and wave scheduling/stall timing. RGP supports RDNA3.5 counter collection on recent drivers. UMR can dump active wave state and registers. Infinity Fabric `DATA_BW` counters can expose MALL/CS traffic, but their Strix Halo instance IDs are undocumented and need controlled traffic experiments.
- These tools validate the model. They do not replace it. The model must represent the internal state that the counters only aggregate, and it must reproduce intermediate counters and traces, not just total runtime.
- Measurement hygiene on this APU: rocprofv3 warns that `power_dpm_force_performance_level` is `auto` and asks for `profile_standard` (`amd-smi set --perf-level STABLE_STD`) for stable counters. For repeatable benchmark runs, prefer the fixed-clock wrapper `amd/tests/deterministic/gfx1151/gpu_clock.sh run -- <benchmark>`: it fixes SCLK at 1500 MHz, rejects targets above 1600 MHz, and restores automatic mode on exit. ATT traces the first dispatch of a kernel, which is cold, so trace a warm dispatch with `--kernel-iteration-range`. Long traces can contain context-switch save/restore packets (`SQ_WAVES_SAVED`/`SQ_WAVES_RESTORED`), and the Infinity Fabric clock drops when few requests are outstanding, so unloaded latency measurements do not represent loaded kernels. Prefer GPU cycle counters over wall time for short kernels.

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
- Replace the remaining gfx1151 placeholders with structural models: the 256 KiB GL1 and 32 KiB L0V hierarchy, MALL and coherent stations, GCEA/SARB and LPDDR5X, MSHRs and queues, cache policies, CPU coherency probes, per-CU VMEM issue port, per-wave in-flight tracker, LDS fragment access shape, and barrier/de-phasing.
- Add the missing execution mechanisms: register scoreboard for gfx1151, block fetch and prefetch, issue arbitration and VOPD dual issue (with `IssueRotation` off for gfx1151), VOPD operand-bank constraints, two-partition LDS, wave-count-dependent WMMA/VALU issue, priority, clause, and `s_sleep`/`s_wakeup`.
- Preserve the functional baseline. Keep all Feather hardware matrices and all microkernel correctness matrices passing as the instruction and timing models evolve.
- Resume microkernel timing calibration only after the structural skeleton and counter parity are in place. Prioritize the attention-driven probes: VMEM issue port and per-wave tracker, WMMA/VALU wave scaling, LDS-fed fragment bandwidth, and barrier/de-phasing. Then follow placement/residency, isolated WMMA, load-use and VMEM readiness, and combined load/WMMA overlap. Treat overload-latch as a diagnostic.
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
- Benchmark clock setup and passwordless sudo: `docs/gfx1151/benchmark-clock.md`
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
