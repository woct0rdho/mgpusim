# gfx1151 Timing Model

## Status

The gfx1151 timing model implements the architectural mechanisms needed to execute wave32 RDNA 3.5 kernels and the scheduling, front-end, scoreboard, VMEM, LDS, barrier, and scratch behavior calibrated across the first five Phase 1 microkernels under one unified `-gpu gfx1151` configuration (with no kernel-class switches): `placement_probe` (WGP and CU mode), 54/54 `wmma-dualwave-scheduler` (`compare_pmc.py` exit `0`, `MAPE 1.23%` busy / `0.90%` wave), all gated `load-use-delay-probe` cells (`compare_load_use.py` exit `0`), `issue-scale-probe` (closed modulo its documented `fp3072`/`fp65536` fetch-wait residuals), and `lds-fragment-probe` (`compare_lds_fragment.py` `268` cycle cells / `573` PMC checks / `0` failures). The next active Phase 1 microkernel is `load-wmma-dualwave-scheduler.md`. General-kernel cycle calibration remains deferred until combined VMEM+LDS+WMMA overlap and the full GL1/GL2/MALL/LPDDR5X memory hierarchy are closed.

rocprof, RGP, and ATT already provide good gfx1151 coverage at the aggregate and trace level. The reason to build this model is not to reproduce those aggregates, but to represent the internal mechanisms, arbitration, queues, and counterfactuals that the profilers cannot observe directly. The tools are the validation layer. The model is the structural hypothesis.

The current platform is a scaffold outside the validated WMMA path: its caches, DRAM, MALL, general fetch, and cross-wave issue settings are incomplete (details below). The RDNA 3.5 register scoreboard and WMMA/VALU FIFO path are enabled and calibrated by the WMMA probe. Each other mechanism needs its own microkernel before being treated as final.

This document replaces an earlier design that wrapped every timing knob in a nested `cu.TimingSpec` profile. That refactor was dropped in favor of the upstream Akita v5 layout: one flat, serializable `cu.Spec` per compute unit and per-architecture geometry in `amd/arch`.

## Calibration boundary

The implemented mechanisms are causal and documented by the ISA:
- wave32 launch and EXEC masking
- architecture-selected CU geometry and resource-allocation rules
- named special instructions (`s_waitcnt_depctr`, `s_clause`, `s_delay_alu`,
  `s_setprio`, `buffer_gl0_inv`)
- scoreboard hazards on EXEC, SCC, and VCC
- asynchronous WMMA/VALU pipe execution with C-reuse forwarding
- private-segment (scratch) address formation and completion
- narrow FLAT load writeback and wide buffer-access coalescing

The model deliberately does not carry the branch's previous probe-fitted constants: asynchronous VMEM completion delays, hot-reload windows, peer-wave and overload penalties, sparse-load bonuses, load-use integer-add schedules, or WMMA peer latencies. The upstream VMEM and pipeline model replaced the code those constants patched, and no direct hardware evidence justified carrying the numbers over. Calibration must re-establish them one mechanism at a time.

Validation must also be counter-by-counter, not only end-to-end. A model that matches one kernel time while attributing the time to the wrong wait reason, cache level, or queue is not a precise timing model. The gfx942 values cannot be reused for gfx1151.

### Non-transferable gfx942 values

The current MI300X preset is calibrated to CDNA3, not to RDNA 3.5. Do not port its numeric values or fitted policies:
- Its wave-issue rotation, two-simple-VALU-per-SIMD-turn rule, VALU issue overlap, uniform f64 cycles, SCC-to-branch wait, block fetch and prefetch policy, and L1I/branch latencies are gfx942 measurements. gfx1151 has wave32 issue, VOPD dual issue, clauses, `s_delay_alu`, and `s_waitcnt_depctr`.
- Its MALL size and bank latency, per-XCD L2 model, HBM3 timings, and fixed clock are CDNA3/MI300X values. gfx1151 has a 32 MB MALL at the coherent stations, a 2 MB L2, a 256-bit LPDDR5X-8000 memory system, and workload-dependent APU clocks.
- Its MFMA/AGPR matrix pipeline, wave64 LDS phase groups, per-XCD dispatch throughput, and discrete-VRAM page-migration model have no direct gfx1151 equivalent.

## Observability and profiler boundary

On the development machine, rocprofv3 exposes gfx1151 counters for stall reasons, instruction mix, occupancy, TCP/GL1/GL2/GCEA traffic, LDS conflicts, and coherence probes. ATT is trace-only on gfx1151 (no perfcounter streaming on Navi), but AMD documents it as strongest validated on gfx1151/1153 and it provides near-cycle-accurate instruction tracing, exact wave paths, and scheduling/stall timing. RGP supports counter collection on RDNA3.5 APUs on recent drivers. UMR can dump active wave state and registers. Infinity Fabric `DATA_BW` counters can expose MALL/coherent-station traffic, although their gfx1151 instance IDs are undocumented.

These tools still do not expose the per-cycle scheduler candidate set, operand-collector and VGPR-bank conflicts, MSHR and queue occupancy, MALL set/way state, GCEA/SARB per-client arbitration, hidden structural hazards, or the full per-wave critical path. That is the part the model must supply. Counter descriptions also warn that several SQ stall counters are nondeterministic or emulated, some use quad-cycle units, `TCP_REQ_sum` was reported as zero in single-pass gfx1151 collection in ROCm Compute Profiler (it now reports accurately across both CUs in the local `rocprofv3` stack), and `max_mclk` may need an `amd-smi` correction. Counter parity therefore requires semantic care, not just matching names.

## Configuration model

### Flat CU specification

`amd/timing/cu/comp.go` keeps the upstream flat `cu.Spec`. The gfx1151 work adds only fields that the RDNA 3.5 allocation and wave32 execution require:
- `ArchitectureType` selects ISA decode and architecture-specific behavior.
- `WavefrontSize` is the number of lanes per wavefront.
- `SGPRAllocationGranularity`, `VGPRAllocationGranularity`, and `LDSAllocationGranularity` round allocations up to hardware quanta.
- `MaxLDSPerWorkGroup` caps a work-group's LDS allocation.
- `MaxBarrierWorkGroups` limits concurrently reserved barrier resources.
- `SingleWaveWGBypassBarrier` lets single-wave work-groups skip the barrier reservation.

`Spec` remains a plain Akita v5 component specification, so the standard checkpoint validator serializes it without custom marshalers.

### Architecture geometry

`amd/arch.Config` now carries the timing geometry that is intrinsic to an architecture: CU and shader-array counts, SIMD count, wave slots, register-file capacities, allocation quanta, and the RDNA 3.5 LDS and barrier limits. `arch.RDNA35Config` records the values used by the gfx1151 platform.

`cu.SpecForArchitecture(archType)` copies that geometry into a fresh `cu.Spec`: SIMD count, wave-pool size, per-SIMD VGPR counts, SGPR count, LDS size, the allocation granularities, the LDS and barrier limits, and the wavefront size. Platform builders remain free to override individual fields.

### gfx1151 platform

`amd/samples/runner/timingconfig/gfx1151` models one logical timing CU per WGP:
- 20 logical CUs, one per WGP, represented as 20 one-CU shader arrays (hardware has 2 shader arrays)
- 4 SIMD32 units per WGP, 16 wave slots per SIMD
- 768 KiB VGPR file per WGP (49,152 lane-dwords per SIMD, 1536 VGPRs per lane) and a 32 KiB SGPR file per WGP (6,784 modeled SGPR words)
- 128 KiB LDS per WGP, 64 KiB maximum per work-group, 64 banks in two 32-bank partitions (one per SIMD pair), with CU and WGP modes
- SGPR, VGPR, and LDS allocation quanta of 8 words, 24 dwords, and 1024 bytes
- 32 barrier reservations per WGP, bypassed by single-wave work-groups
- SIMD allocation order `0, 2, 1, 3`
- Simulated `HW_ID1` from the dispatcher allocation and per-CU WGP/shader-array/shader-engine topology. `HW_ID2` queue/pipeline identity is not modeled

The command processor observes the same geometry through the CU dispatcher view, so work-group residency uses the RDNA 3.5 rules instead of GCN3 defaults.

The hardware target that the platform should converge to has, per AMD's GPU specifications and the RDNA 3.5 ISA: 32 KiB L0 vector per CU (two per WGP), 16 KiB L0 scalar per WGP, 32 KiB L0 instruction per WGP, 256 KiB GL1 per shader array (shared by 10 WGPs), 2 MiB GL2, and a 32 MiB MALL at the coherent stations, fed by a 256-bit LPDDR5X-8000 memory system.

The current platform has closed the first four Phase 1 microkernels (rebased onto upstream `13722fd89` / `akita v5.7.3`) under one consistent `-gpu gfx1151` model: the register scoreboard, asynchronous WMMA/VALU pipe (8-entry shared WMMA/VALU credit window, 5-entry ordinary VALU FIFO without double-gating behind active WMMAs, ATT-verified quarter-rate 4-pass 32-bit integer multiply and transcendentals), RDNA 3.5 `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` 4-cycle-quantum arbitration with a uniform-reset per-SIMD 32-bit LFSR tie-breaker (zero kernel-class switches), four per-SIMD 4-entry in-order SALU FIFOs and branch pipelines, `SCCToBranchCycles = 9` armed by SALU FIFO instructions, `saluResultLatency = 2`, FIFO-draining `s_getreg_b32`, modulo-64 `s_sleep`/`s_wakeup`/`s_code_end`, per-field `s_waitcnt_depctr` deadlines, 1-cycle RDNA 3.5 SMEM issue with concurrent per-SIMD peer-SMEM contention (`hasPeerSMEMInFlight`), L0S/L0I/L2 calibration, not-taken branch fallthrough, a `4 x 64 B` (`256 B`) demand-fetch window with `S_SET_INST_PREFETCH_DISTANCE` retention, a shared per-SIMD `4 KiB` (`32 x 128 B`) FIFO front buffer with 4-cycle serial tag-lookup on taken-branch front-buffer misses, pending-line coalescing, per-SIMD fetch ports, 4-SIMD/cycle InstMem reply drain, modulo L1I set indexing, `log2PageSize = 21` hugepages, 1-cycle `VectorMemoryUnit.Run()` drain order, two per-CU VMEM ports (`WithL1VPartitions(2)`), and two 32 KiB per-CU 4-way `SetMappingModulo` L0V caches (`VMemResultLatency = 0`, `WithL1VBankLatency(41)`, L1S `7`, L1I `6`, L2 `BankLatency = 50`, post-L2 warm-MALL `idealmemcontroller` latency `239`) are wired.

Closed in `load-use-delay-probe.md`: `SetMappingModulo` 4-way 32 KiB L0V (`WithL1VBankLatency(41)`, `VMemResultLatency = 0`, controller `239` behind L2 `50`), `WavefrontStateTracker` VMEM/special/waitcnt attribution, `s_addk_i32`/`s_mulk_i32` opcode split, quarter-rate 4-pass 32-bit integer multiply (`v_mul_lo_u32`/`v_mad_u64_u32`), Study 1-4 gates (including `GL2C_MISS`-verified Study 4 per-CU return blocking), and the verified-ramped 1500/2500 MHz split (`L0V = 71 cyc + 0.0 ns`, `warm MALL = 301.6 cyc + 43.7 ns`, `LPDDR5X = 286.4 cyc + 164.5 ns`). Post-closure `compare_load_use.py` exits `0` on all gated cells (`-1.65%..-0.85%` baseline, L0V wait `71.00`, warm-MALL `367`, `0x03 ring=64` spill `125` vs `133` hardware), and `compare_pmc.py` passes 54/54 WMMA cells (`MAPE 1.23%` busy / `0.90%` wave).

Closed in `issue-scale-probe.md`: fake per-wave instruction-cache tags/miss cycles and the shared-builder L1S leak are deleted, the real `L1ICache -> L2Cache` path plus shared per-SIMD `4 KiB` FIFO front buffer is wired, and Studies 1-3 plus Study 4 (`fp128..fp8192` and `fp65536` cycles/misses + single-wave fetch) pass under the unified model. Two hardware-verified residuals remain documented and deferred: `fp3072-pf0-0x11` fetch wait (`10.00` vs `11.54`, `0.04` cyc past `±1.50` inside hardware `[10.08, 11.79]` jitter) and `fp65536-0xff` `SQ_WAIT_IFETCH` (`+9.6%..+14%`), traced via ATT to the unmodeled two-level `GL1`/`GL2` next-line instruction prefetch pair (deferred to `cache-hierarchy-bw-probe.md`). Phase 1 now advances to `lds-fragment-probe.md`, followed by `load-wmma-dualwave-scheduler.md` and `cache-hierarchy-bw-probe.md`.

The LDS bank layout needs particular care. The ISA describes 128 KiB per WGP as 64 banks of 512x32-bit two-port RAMs, split into two 32-bank sets that each serve a pair of SIMD32s. ROCm Compute Profiler's gfx1151 SoC file reports 32 banks per CU, which matches one partition. A model that flattens this to a single 32-bank array will mispredict conflict and capacity behavior.

## Implemented mechanisms

### Wave32 execution

The launch wave size travels from `DeviceProperties.WavefrontSize` through the driver request, `KernelLaunchInfo`, and the grid builder into the formed wavefronts. The emulator and timing CU size their vector register files and lane loops from the wavefront, and every EXEC write is masked to the active lane count. Register initialization and the ISA debugger use the same lane count.

### Instruction names across architectures

Opcode numbers collide between GCN3 and RDNA 3.5. The disassembler records the decoded name, and the emulator and timing model dispatch on names for special instructions, timing classification, and ALU operations. Opcode-based fallbacks remain only for legacy opcode-only test fixtures.

### Scheduler special instructions

The scheduler executes, by name:
- `s_endpgm`, `s_barrier` (with RDNA 3.5 active/release/wake timing and single-wave bypass), and `s_waitcnt` with the upstream semantics
- `s_waitcnt_depctr`: each dependency counter has a measured producer deadline: `va_vdst` `12` cycles (drain `1` when only `VA_VDST` waits), `va_sdst` `18`, `va_vcc` `16`, `sa_sdst` `7`, `va_ssrc` `7`. A wait blocks until the named producer deadline and then drains for one cycle. The scalar-ALU filler knee and `sa_sdst`/`va_ssrc` jumps match hardware (`36/36/36/36/39`).
- `s_clause`: bits `[5:0]` of the immediate encode a clause length (`N + 1`, `2..63` on gfx11.5, plus optional `BREAK_SPAN` in bits `[11:8]`). `IssueArbiter` scopes clause priority to the owning SIMD and checks `canIssueWave`. Clause duration, `BREAK_SPAN`, cross-SIMD contention, and `WavefrontStateTracker` alignment are calibrated and closed in `issue-scale-probe.md`.
- `s_delay_alu`: the immediate names VALU and scalar issue slots. `instid0` targets the next instruction and `instid1` targets the instruction `instskip` positions later (`SAME` = the next instruction, `NEXT` = the second, `SKIP_1` = the third). VALU dependencies 1 to 7 use the producer's actual completion cycle: five cycles for an ordinary VALU, eight cycles for quarter-rate VALU (`v_mul_lo_u32`, `v_mad_u64_u32`, transcendentals), and the assigned WMMA pipe completion for a WMMA. Scalar dependencies 9 to 11 resolve 1 to 3 cycles after the last scalar issue.
- `s_setprio`: bits `[1:0]` of the immediate set the wave's user priority. The per-SIMD arbiter compares `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` (4-cycle age quantum) and breaks equal-key ties with a uniform-reset per-SIMD 32-bit LFSR, matching all same-priority and unequal-priority gates in `issue-scale-probe.md`.
- `s_sleep`: sleeps until the next multiple of the free-running 64-cycle tick counter (`((now/64)+N)*64`), not a fixed `42+64*(N-1)` delay. `s_wakeup` wakes sleeping waves early and matches all 11 sleep/wakeup cells in `issue-scale-probe.md`.
- `buffer_gl0_inv`: completes without side effects.

The attention target still needs `s_sendmsg` VGPR deallocation before `s_endpgm` and barrier de-phasing / producer-consumer overlap. Barrier cost and skew are now modeled in `lds-fragment-probe.md`. These remaining items are gating for attention, not optional diagnostics.

### Scoreboard

The scoreboard tracks EXEC as an implicit destination of the `saveexec` family and of branches that read it. Instructions that read SCC, VCC, or EXEC wait for the corresponding producer latency. `AnyVGPRBusy` exposes the aggregate busy state that `s_waitcnt_depctr` needs. RDNA3.5 ordinary VALU destinations are busy for five cycles (quarter-rate 4-pass VALUs such as `v_mul_lo_u32`/`v_mad_u64_u32` and transcendentals occupy the VALU pipe for 4 cycles and are ready at `exec + 8`). SALU instructions issue into a 4-entry in-order per-SIMD SALU FIFO (`saluResultLatency = 2`, with `execCycle`-anchored SCC/SGPR deadlines). `s_getreg_b32` drains both the VALU and SALU FIFOs and does not arm SALU SCC/SGPR forwarding. VALU writes of VCC keep `VCCBusy` for `17` cycles, and scalar reads after a VALU-source SGPR dependency wait `8` cycles (`VALUToScalarNotBefore = 7`).

Ordinary VALU/VOPD issue ahead of a VALU-only VGPR RAW hazard into the 5-entry per-SIMD VALU FIFO (bypassing the 5-entry double-gate when queued inside the 8-entry shared credit window behind an active WMMA). Stage 2 enforces in-order execution and result readiness. A WMMA destination is busy until its assigned FIFO completion, except on an adjacent C-reuse edge, where the accumulator is forwarded in the pipe. A VOPD uses the same five-cycle result latency as other VALU instructions.

### WMMA issue, VMEM staging, and LDS fragments

WMMA issues in one cycle into a four-entry per-SIMD FIFO ahead of a ~33-cycle matrix pipe, and adjacent WMMAs targeting the same accumulator forward C back-to-back. The pipe uses a 33-cycle interval plus one cycle every third WMMA (33.33 average) and a 35-cycle non-C-reuse result latency. Every non-WMMA VALU instruction advances the next WMMA admission by one cycle. The charge applies to the next admission, not to WMMAs already in flight. RDNA3.5 decoders pass instructions through in the issue cycle and every VALU/VOPD occupies one issue cycle. All 54 WMMA cells pass `compare_pmc.py` (`MAPE 1.23%` busy / `0.90%` wave, `dICache = 0` and fetch wait `5.0` on all 54 cells).

The earlier 54%/114% high-wave error came from a shared four-entry vector-decoder FIFO that let one SIMD's WMMAs starve the other SIMDs' prologue instructions. Limiting the queue to one instruction per SIMD and using per-SIMD `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` + LFSR arbitration fixed that structural error.

VMEM staging is calibrated in `load-use-delay-probe.md`. SOPK `s_waitcnt_vmcnt`/`vscnt`/`lgkmcnt` waits, `s_waitcnt_depctr va_vdst(0)` (`12`-cycle producer + `1`-cycle drain), `SEG=GLOBAL` `LGKMCNT` exclusion, two per-CU VMEM ports, two 32 KiB 4-way modulo-indexed `512`-MSHR L0V caches (`WithL1VBankLatency(41)`), `log2PageSize = 21`, 1-cycle VMEM stage drain, not-taken branch fallthrough, and `VMemResultLatency = 0` with `L2 = 50` and post-L2 memory latency `239` are wired under the unified default `-gpu gfx1151` model.

The front end keeps the real `L1ICache -> L2Cache` path, 64 B fetch blocks in a `4 x 64 B` per-wave IB with `S_SET_INST_PREFETCH_DISTANCE` behind-PC retention, a shared per-SIMD `4 KiB` (`32 x 128 B`) FIFO front buffer with 4-cycle serial tag-lookup on taken-branch front-buffer misses and pending-line coalescing, per-SIMD fetch ports, 4-SIMD/cycle InstMem reply drain, and modulo L1I set indexing. The old per-wave `InstCacheTags`/`InstCacheMissCycles` table and shared-builder L1S leak are deleted. Wavefronts track fetch epochs with pending-block buffering and resync after branch redirects. `issue-scale-probe.md` is closed, with `fp65536-0xff` GL1/GL2 next-line instruction prefetch deferred to `cache-hierarchy-bw-probe.md`.

All 54 WMMA cells (`MAPE 1.23%/0.90%`), all gated `load-use-delay-probe` cells, and `issue-scale-probe` pass under this unified `-gpu gfx1151` configuration. Off-WGP GL1/GL2/MALL/DRAM and multi-clock-domain (`SCLK`/`FCLK`/`UCLK`) calibration live in `load-wmma-dualwave-scheduler.md` and `cache-hierarchy-bw-probe.md`.

LDS fragment access is calibrated in `lds-fragment-probe.md`: the model represents the two 32-bank 1R/1W partitions, CU versus WGP mode, wave32 16x16 fragment lane duplication (`0..15` == `16..31`), row-pitch cliffs (`234 GB/s` versus `46 GB/s`), `28/14/7`-cycle unaligned penalties, and the hardware `s_barrier` active/release/wake timing. LDS metrics record instruction cycles, active cycles, bank conflicts, unaligned stalls, and memory violations alongside `WavefrontState.lgkm_wait` / `issue_wait_lds` / `barrier_wait`.

Scratch accesses complete locally: the vector-memory unit reads and writes the wavefront's private segment and retires the instruction without a memory transaction. Narrow FLAT loads widen to a full dword on writeback, and wide buffer accesses reserve four VGPRs. FLAT scalar-address sentinels `0x7F`, `124`, and `0` mean "no scalar base".

### Scratch allocation

`prepareLocalMemory` copies the kernel's private-segment size into the dispatch packet. Before a wave starts, the CU sizes its scratch from the packet or code object and scans the kernel's instructions for a larger required per-lane allocation. The allocation is rounded to a dword per lane. Unsupported scratch-relevant opcodes fail explicitly instead of under-allocating. Both the emulation CU and the timing CU use the same inference rule.

## Diagnostics

When metric reporting is enabled, the runner records:
- `mgpusim_cu_timing_specs`: one row per timing CU with its location, architecture, and the complete flat `cu.Spec` as JSON.
- `WavefrontState.*` and `FrontendState.*` wave-cycle breakdowns per CU.
- `SchedulerPopulation.*` per-CU and per-SIMD ready and running wave populations, averages, and maxima.
- `LDSMetrics.*` per-WGP LDS instruction/active/conflict/unaligned/inst-cycle counters.

The trackers are injected by `--report-all` or individually by `--report-wavefront-state`, `--report-frontend-state`, and `--report-scheduler-population`. `run_timing_probe.sh` runs the Feather harnesses with all trackers enabled and writes wave-state, front-end, scheduler-population, timing-specification, and launch summaries next to the raw SQLite metrics.

These diagnostics describe what the current model does. They are not evidence that the modeled latencies match hardware.

## Validation

```bash
go build ./...
go test ./...
golangci-lint run ./... --timeout=10m

./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored
```

The full hardware-oracle matrices and the Phase 1 microkernel matrices are indexed in `plan.md`. Functional correctness and previously passed microkernel gates are strict regression gates: timing work must neither change bit-for-bit hardware comparisons nor regress an earlier calibrated probe. Timing changes also need counter-level validation: compare simulator issue counts, wait reasons, cache hit/miss, LDS conflicts, and queue stalls against rocprof/RGP/ATT measurements, not only kernel time. Keep clock/power state separate from the microarchitecture model.

## Calibration order

Resume calibration only after the structural skeleton and counter parity are in place, one mechanism at a time:
- Build the observability harness and counter-parity layer: rocprof PMCs, ATT traces, RGP captures, UMR wave dumps, clock/power telemetry, and fabric `DATA_BW` counters on the hardware side. Matching issue, wait, cache, LDS, and queue counters on the simulator side.
- Model the front end and scheduler: L0I, block fetch, prefetch distance, branch targets, clauses, per-SIMD issue and arbitration, VOPD pairing and VGPR banks, `s_delay_alu`, `s_setprio`, `s_waitcnt_depctr`, barrier/de-phasing, and `s_sleep`/`s_wakeup`.
- Model execution and LDS: VALU latency/throughput by class, scoreboard and wait-counter semantics, WMMA/VALU issue scaling with waves, the two 32-bank LDS partitions, CU/WGP modes, fragment lane duplication, pitch, and bank conflicts.
- Model the memory hierarchy: L0V/L0S, GL1, GL2, MALL at the coherent stations, GCEA/SARB, LPDDR5X, MSHR/queues, write-combining, atomics, cache policies (GLC/SLC/DLC, no-allocate/streaming), and CPU coherency probes.
- Model compute-load overlap: per-CU VMEM issue port, per-wave in-flight tracker, VMEM pipeline and queue occupancy, outstanding-load limits, issue-time VGPR reads, return ordering, store/atomic acknowledgement, flat dual-path behavior, and load clauses. Return ordering includes the shared, in-order VMEM completion queue across waves that RDNA 3.5 inherited from RDNA 3 (RDNA 4 removed it): a wave's `s_waitcnt vmcnt` waits behind earlier requests of other waves. Its scope and depth come from placement and attention-shaped probes, not from a load-only threshold.
- Validate on held-out Feather FP16/scaled-MM tiles and the microkernel matrices, comparing intermediate counters and ATT timelines as well as total time. Close the LDS-fed WMMA, VMEM port/tracker, WMMA/VALU scaling, barrier/de-phasing, and L2/MALL/LLC gates before starting attention. Keep clock/power state separate from the microarchitecture model.
- After the matmul gates, calibrate the FeatherAttn bf16 D128 forward: LDS fragment bandwidth and fragment sharing, softmax VALU across occupancy, staging behavior, barrier/de-phasing, priority/clause/sleep-wakeup, and persistent/LLC-aware tile order. Validate trends and counters, not only runtime.

Add a new timing rule only with a probe or counter that isolates it, and record its evidence in the corresponding microkernel document.
