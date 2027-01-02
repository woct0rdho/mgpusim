# gfx1151 Timing Model

## Status

The gfx1151 timing model implements the architectural mechanisms needed to execute wave32 RDNA 3.5 kernels and the scheduling, front-end, scoreboard, VMEM, LDS, barrier, scratch, cache-hierarchy, and launch/epilogue behavior calibrated by all nine Phase 1 microkernels under one unified `-gpu gfx1151` configuration (with no kernel-class switches).

Closed Phase 1 probes (see each probe doc for detailed measurements and gates):
- `placement-probe.md`: WGP/CU placement and `HW_ID1`.
- `wmma-dualwave-scheduler.md`: register-only WMMA/VALU/VOPD compute scheduling.
- `load-use-delay-probe.md`: VMEM latency, L0V retention, hiding, burst scaling, and return ordering.
- `issue-scale-probe.md`: SALU/branch, arbitration, clauses/priority/sleep, `depctr`, and L0I/front-buffer behavior.
- `lds-fragment-probe.md`: two-partition LDS, WMMA fragments, and barriers.
- `wmma-hazard-and-vgpr-probe.md`: shared 8-entry VALU/WMMA FIFO, two-stage `s_delay_alu`, SALU staging backpressure, and same-SIMD VGPR-port arbitration.
- `vmem-burst-port-probe.md`: RDNA 3.5 VMEM front-end, per-SIMD VMEM FIFO, SQ->TA bus, TA queue, L0V ports, TD return bus, store bus, `VA_VDST`/`VM_VSRC` interlocks, and `VMemMetrics.*`.
- `load-wmma-dualwave-scheduler.md`: double-buffered VMEM+LDS+WMMA staging, single-ported 32-bank LDS partitions, shared MEM/LDS issue port and operand bus, `s_clause` bus ownership, and `sleep_wait`.
- `cache-hierarchy-bw-probe.md`: 5-tier multi-clock hierarchy (`L0V` -> `GL1` -> `GL2` -> `MALL` -> `LPDDR5X`), `wnacache` subline byte-valid write-allocate, `lineadapter` dirty-sector beats, `fairconn` xbars, `L0S`/`SMEM`, `buffer_gl0_inv`, cached `scratch_*`, and coalescing/stores.
- `launch-epilogue-valu-probe.md`: dual-clock CP/MEC launch and 2-SE SPI dispatch pacing, multi-WG co-residency, `s_sendmsg(MSG_DEALLOC_VGPRS)`, epilogue `ds_store_b16`/`d16_hi` + quad-paired `ds_load_b128`, hot VALU/SALU/SFPU/`TRANS32`/`v_cmpx_*`/SMEM `s_clause`, and physical 4-bank WMMA cadence.
- `attn-pipe-probe.md`: `TRANS32 <-> WMMA` shared-FIFO serialization with free `VALU` overlap, behind-WMMA `VALU -> VALU` RAW `PipeEnd`, `v_readlane_b32 -> VALU` `SGPRFromVALU` + post-FIFO `VA_SDST`, BF16 literal-`0` `Src2` bank-conflict rules, attention LDS fragment layouts / counted `lgkmcnt`, and `global_store_d16_hi_b16`.

Phase 1 and Phase 2 (Feather `mm_fp16`, see `mm-fp16-validation.md`) are complete under the unified `-gpu gfx1151` configuration. Phase 3 advances to `scaled_mm` and `FeatherAttn`.

rocprof, RGP, and ATT already provide good gfx1151 coverage at the aggregate and trace level. The reason to build this model is not to reproduce those aggregates, but to represent the internal mechanisms, arbitration, queues, and counterfactuals that the profilers cannot observe directly. The tools are the validation layer. The model is the structural hypothesis.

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

These tools still do not expose the per-cycle scheduler candidate set, operand-collector and VGPR-bank conflicts, MSHR and queue occupancy, MALL set/way state, GCEA/SARB per-client arbitration, hidden structural hazards, or the full per-wave critical path. That is the part the model must supply.

Counter descriptions also warn that several SQ stall counters are nondeterministic or emulated, some use quad-cycle units, `TCP_REQ_sum` was zero in single-pass gfx1151 collection in ROCm Compute Profiler (it now reports accurately across both CUs in the local `rocprofv3` stack), and `max_mclk` may need an `amd-smi` correction. Counter parity therefore requires semantic care, not just matching names.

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

The platform implements the full calibrated Radeon 8060S topology across all nine Phase 1 probes under one unified `-gpu gfx1151` configuration:
- Launch and residency: dual-clock CP/MEC launch/completion (`900 ns + 2520` SCLK cy), 2-SE SPI wave pacing (`Alg = "per-die"`, `NumDies = 2`, `1 wave/cy`, `2 cy/WG` floor, per-wave `LaunchReadyAt`), balanced per-SIMD wave-slot allocation, and `s_sendmsg(MSG_DEALLOC_VGPRS)` early VGPR release prior to `s_endpgm` `vscnt(0)` drain.
- Register and compute pipes: scoreboard with `VCCFromVALU` carry forwarding, VOP3b `VA_SDST` (anchored at post-FIFO `execCycle`), `v_readlane_b32 -> VALU` `SGPRFromVALU` RAW (preserving 0-cy VOP3b carry-in bypass), `VGPRFromWMMA` vs ordinary-VALU RAW separation, `SA_SDST -> VCC`, `EXECVALUUntil`, and `v_cmpx_*` EXEC hazards. Shared 8-entry VALU/WMMA/TRANS32 post-issue FIFO (`5` execution + `3` staging) with two-stage `s_delay_alu` and physical 4-bank `{A},{B},{C,C+1}` FP16/BF16 WMMA cadence (`32/33/34` cy, skipping non-VGPR literal-`0` `Src2`). Full/half/quarter-rate VALU (including half-rate 64-bit shifts/compares). Quarter-rate `TRANS32` pipe (`TransFIFO`, `TransPipeReady`, `TRANS32_DEP_*`) overlapping freely with ordinary `VALU` while serializing with `WMMA`. Half-rate integer SALU multiply (`2 cy/op`, `3 cy` RAW) and pipelined `WriteSFPU` (`1 cy/op`, `4 cy` RAW). Staging-slot-owner SALU backpressure, and `[Start+8, Start+13)` same-SIMD VGPR-port arbitration.
- Scheduling, scalar, and front end: 4-cycle-quantum per-SIMD LFSR arbitration (with per-WGP SQG seeding and `ExeUnitSpecial` excluded from LFSR consumption), shared per-SIMD MEM/LDS issue port, four per-SIMD 4-entry SALU FIFOs, `s_getreg_b32` FIFO/SALU/`VA_VDST` drain, `s_clause` on VMEM/LDS/SMEM, modulo-64 `s_sleep`/`s_wakeup`/`s_code_end`, `4 x 64 B` demand-fetch window, shared `4 KiB` FIFO front buffer, `32 KiB` modulo L0I, and `16 KiB` 4-way GF(2) XOR `L0S` with `SALU <-> SMEM` hazards and 4-wide return drain.
- Memory and LDS hierarchy: RDNA 3.5 VMEM front-end (`rdna35vmem.go`, 63-entry `vmcnt`/`vscnt`, 8-entry per-SIMD FIFO, shared SQ->TA/LDS bus, `waveHasPendingBusWAR`, 48-entry TA queue, `128 B/cy` TD return bus, `64 B` sector store bus, `VMemStoreAckLatency = 108`, cached dword-interleaved `scratch_*`), two single-ported 32-bank 64 KiB LDS partitions (`ds_store_b16`/`d16_hi` native 2B alignment and odd-byte RMW, quad-paired `ds_load_b128/b96`), and the 5-tier multi-clock cache/memory hierarchy:
  - Per-CU `32 KiB` `8`-set * `32`-way strict-LRU GF(2) XOR `L0V` (`buffer_gl0_inv` control invalidation handshake) -> per-CU `128 B/cy` `L0VLink`.
  - `4 * 256 KiB` per-SA `GL1` (`4` banks * `64 KiB`, `256 B` interleave, `DiscardNonTemporalFills`, `BankOut` `MinWriteCycles = 2` per-bank store cadence, and `L0ILink` `256 B` pair-prefetch buffer for `L0I -> GL2` paired with `COMPUTE_PGM_RSRC3.INST_PREF_SIZE` WGP launch preload) -> `256 B/cy` read / `2 * 64 B` dirty-sector write `GL2Link` (`lineadapter`, `fairconn` xbars).
  - `8 * 256 KiB` `256 B`-interleaved `GL2` and `16 * 2 MiB` `256 B`-interleaved (`addr[11:8]`) `2133 MHz` FCLK write-back `MALL` (`wnacache` with byte-valid `SublineWriteAllocate` zero-RFO, `InsertNonTemporalAtLRU`, `8` `MALLInterface`s -> `8` `MALLFabric`s with `Width = 1` shared `64 B/FCLK-cy` R+W port and `WriteHeaderCycles = 1`, splitting on `addr[11]`) -> `16`-subchannel `230 MHz` `LPDDR5X-8000` DRAM (`235.5 GB/s` aggregate, `log2PageSize = 21`).

The LDS bank layout needs particular care. Each 64 KiB partition has one single-ported 32-bank SRAM array serving at most one `{read, write}` bank round per cycle (verified in `lds-fragment-probe.md` and `load-wmma-dualwave-scheduler.md`). A model that flattens the two partitions or allows parallel conflicted read+write rounds per partition mispredicts conflict and capacity behavior.

## Implemented mechanisms

### Wave32 execution

The launch wave size travels from `DeviceProperties.WavefrontSize` through the driver request, `KernelLaunchInfo`, and the grid builder into the formed wavefronts. The emulator and timing CU size their vector register files and lane loops from the wavefront, and every EXEC write is masked to the active lane count. Register initialization and the ISA debugger use the same lane count.

### Instruction names across architectures

Opcode numbers collide between GCN3 and RDNA 3.5. The disassembler records the decoded name, and the emulator and timing model dispatch on names for special instructions, timing classification, and ALU operations. Opcode-based fallbacks remain only for legacy opcode-only test fixtures.

### Scheduler special instructions

The scheduler executes, by name:
- `s_endpgm`, `s_barrier` (implemented in `lds-fragment-probe.md`), and `s_waitcnt` with the upstream semantics
- `s_waitcnt_depctr`: each dependency counter has a measured producer deadline: `va_vdst` `12` cycles (drain `1` when only `VA_VDST` waits), `va_sdst` `18`, `va_vcc` `16`, `sa_sdst` `7`, `va_ssrc` `7`. A wait blocks until the named producer deadline and then drains for one cycle. The scalar-ALU filler knee and `sa_sdst`/`va_ssrc` jumps match hardware (`36/36/36/36/39`).
- `s_clause`: bits `[5:0]` of the immediate encode a clause length (`N + 1`, `2..63` on gfx11.5, plus optional `BREAK_SPAN` in bits `[11:8]`). `IssueArbiter` scopes clause priority to the owning SIMD and checks `canIssueWave`. Clause and cross-SIMD contention behavior are covered in `issue-scale-probe.md`.
- `s_delay_alu`: the immediate names VALU and scalar issue slots. `instid0` targets the next instruction and `instid1` targets the instruction `instskip` positions later (`SAME` = the next instruction, `NEXT` = the second, `SKIP_1` = the third). Per ISA §5.7, `s_delay_alu` co-issues in zero cycles after non-branch instructions and occupies one issue cycle at branch targets. VALU dependencies 1 to 7 use two-stage release (`+9` cycles for WMMA, `+5` for 1-pass VALU/VOPD, `+8` for 4-pass VALU when fewer than 5 credits precede the producer, switching to credit-promoted release when queued in the 3-entry front-end staging buffer), with per-wave 4-entry tracker saturation when a wave owns `>= 5` credits. Scalar dependencies 9 to 11 resolve 1 to 3 cycles after the last scalar issue.
- `s_setprio`: bits `[1:0]` of the immediate set the wave's user priority. The per-SIMD arbiter compares `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` (4-cycle age quantum) and breaks equal-key ties with a uniform-reset per-SIMD 32-bit LFSR, matching all same-priority and unequal-priority gates in `issue-scale-probe.md`.
- `s_sleep`: sleeps until the next multiple of the free-running 64-cycle tick counter (`((now/64)+N)*64`). `s_wakeup` wakes sleeping waves early.
- `s_sendmsg`: `MSG_DEALLOC_VGPRS` (`0x03`) releases the wave's VGPR allocation immediately while preserving wave-slot/LDS/SGPR ownership and `s_endpgm` implicit `vscnt(0)` store-ack drain (see `launch-epilogue-valu-probe.md`).
- `buffer_gl0_inv`: issues a real `CmdPause`/`CmdInvalidate`/`CmdEnable` control handshake against the owning CU's `L0V` cache (see `cache-hierarchy-bw-probe.md` and `launch-epilogue-valu-probe.md`).

### Scoreboard

The scoreboard tracks EXEC as an implicit destination of the `saveexec` family and of branches that read it. Instructions that read SCC, VCC, or EXEC wait for the corresponding producer latency. `AnyVGPRBusy` exposes the aggregate busy state that `s_waitcnt_depctr` needs.

RDNA3.5 ordinary VALU destinations are busy for five cycles (quarter-rate 4-pass VALUs such as `v_mul_lo_u32`/`v_mad_u64_u32` and transcendentals occupy the VALU pipe for 4 cycles and are ready at `exec + 8`). SALU instructions issue into a 4-entry in-order per-SIMD SALU FIFO (`saluResultLatency = 2`, with `execCycle`-anchored SCC/SGPR deadlines). `s_getreg_b32` drains both the VALU and SALU FIFOs and does not arm SALU SCC/SGPR forwarding. VALU writes of VCC keep `VCCBusy` for `17` cycles, and scalar reads after a VALU-source SGPR dependency wait `8` cycles (`VALUToScalarNotBefore = 7`).

Ordinary VALU/VOPD and WMMA issue ahead of VALU/WMMA VGPR RAW hazards into the shared 8-entry per-SIMD post-issue FIFO (ordinary VALUs bypass the 5-entry FIFO double-gate when queued behind an active WMMA). Stage 2 enforces in-order execution, writeback readiness (`completion + 6` for WMMA, 3-cycle operand read lead), and C-accumulator forwarding across non-overwriting VALUs. A VOPD uses the same five-cycle result latency as other VALU instructions.

### WMMA issue, VMEM staging, caches, and LDS fragments

WMMA and VALU/VOPD issue in one cycle into one shared 8-entry per-SIMD post-issue FIFO (`5` execution + `3` staging entries). WMMA cadence follows the physical 4-bank `{A},{B},{C,C+1}` VGPR operand-port conflict rule (`32/33/34` cycles, see `launch-epilogue-valu-probe.md`). Transcendentals (`v_rcp_f32`, `v_exp_f32`, etc.) execute on a separate parallel quarter-rate `TRANS32` pipe (`TransFIFO` depth `4`, `s_delay_alu TRANS32_DEP_*`).

The earlier 54%/114% high-wave error came from a shared four-entry vector-decoder FIFO that let one SIMD's WMMAs starve the other SIMDs' prologue instructions. Limiting the queue to one instruction per SIMD and using per-SIMD `{min(3, SysPrio + UserPrio), WaveAge[3:0]}` + LFSR arbitration fixed that structural error.

VMEM staging, cache hierarchy, and LDS fragment mechanisms are wired under the unified `-gpu gfx1151` configuration across `amd/timing/cu/`, `amd/timing/wnacache/`, `amd/timing/lineadapter/`, `amd/timing/fairconn/`, and `amd/samples/runner/timingconfig/gfx1151/`:
- Front-end instruction fetch uses `L1ICache -> GL2Direct`, a `4 x 64 B` per-wave IB with `S_SET_INST_PREFETCH_DISTANCE` retention, a shared per-SIMD `4 KiB` FIFO front buffer, per-SIMD fetch ports, 4-SIMD/cycle drain, and fetch-epoch resync on redirects.
- Global and cached `scratch_*` accesses traverse the calibrated 5-tier multi-clock hierarchy (`L0V -> GL1 -> GL2 -> MALL -> LPDDR5X`) with `GLC`/`DLC` policies, byte-valid subline write-allocate (zero RFO), dirty-sector `lineadapter` serialization, `waveHasPendingBusWAR`, and `buffer_gl0_inv` control invalidation. Private-segment fallback applies only when `ScratchBase == 0`.
- Narrow FLAT loads widen to a full dword on writeback, wide buffer accesses reserve four VGPRs, RDNA 3.5 `GLOBAL_*` treats `SAddr = 124` (`NULL`) as no scalar base (`Addr.RegCount == 2`) and `SAddr = 0` as `s[0:1]`, and generic `FLAT` (`SEG = 0`) normalizes `SAddr` to OFF.

Details and calibrated evidence for each subsystem live in the individual probe documents (`load-use-delay-probe.md`, `issue-scale-probe.md`, `lds-fragment-probe.md`, `wmma-hazard-and-vgpr-probe.md`, `vmem-burst-port-probe.md`, `load-wmma-dualwave-scheduler.md`, `cache-hierarchy-bw-probe.md`, and `launch-epilogue-valu-probe.md`).

### Scratch allocation

`prepareLocalMemory` copies the kernel's private-segment size into the dispatch packet. Before a wave starts, the CU sizes its scratch from the packet or code object and scans the kernel's instructions for a larger required per-lane allocation. The allocation is rounded to a dword per lane. Unsupported scratch-relevant opcodes fail explicitly instead of under-allocating. Both the emulation CU and the timing CU use the same inference rule.

## Diagnostics

When metric reporting is enabled, the runner records:
- `mgpusim_cu_timing_specs`: one row per timing CU with its location, architecture, and the complete flat `cu.Spec` as JSON.
- `WavefrontState.*` and `FrontendState.*` wave-cycle breakdowns per CU.
- `SchedulerPopulation.*` per-CU and per-SIMD ready and running wave populations, averages, and maxima.
- `LDSMetrics.*` per-WGP LDS instruction/active/conflict/unaligned/inst-cycle counters.
- `VMemMetrics.*` per-WGP VMEM front-end/TA/return/store-bus counters (`bus_active_cycles`, `bus_stall_cycles`, `ta_flat_cycles`, `return_bus_cycles`, `store_bus_cycles`).

The trackers are injected by `--report-all` or individually by `--report-wavefront-state`, `--report-frontend-state`, and `--report-scheduler-population`. `run_timing_probe.sh` runs the Feather harnesses with all trackers enabled and writes wave-state, front-end, scheduler-population, timing-specification, and launch summaries next to the raw SQLite metrics.

These diagnostics describe what the current model does. They are not evidence that the modeled latencies match hardware.

## Validation

```bash
go build ./...
go test ./...
golangci-lint run ./... --timeout=10m

./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --jobs 32
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes lds,wmma,load-use,issue-scale,wmma-hazard,vmem-burst,load-wmma,cache-hierarchy-bw,launch-epilogue-valu --jobs 32
```

Validation covers repository builds, unit and architecture tests, lint, the anchored `mm_fp16` and `scaled_mm` hardware-oracle matrices, and all calibrated microkernel timing gates through the centralized tracked runner. The full hardware-oracle and Phase 1 microkernel matrices are indexed in `plan.md`.

Functional correctness and previously passed microkernel gates are strict regression gates: timing work must not change bit-for-bit hardware comparisons or regress an earlier calibrated probe. Timing changes also require counter-level validation against rocprof/RGP/ATT issue counts, wait reasons, cache hit/miss, LDS conflicts, and queue stalls, not only kernel time. Clock/power state remains separate from the microarchitecture model.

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
