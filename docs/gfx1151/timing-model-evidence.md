# gfx1151 Timing-Model Evidence and Source Map

This document records the hardware evidence, observability, and methodology behind the gfx1151 timing-model plan in `plan.md` and `timing-infrastructure.md`. It separates what hardware tools already observe well from what the model must represent, and it explains why the gfx942/MI300X timing values cannot be ported.

## Purpose: why build a model when rocprof knows gfx1151

rocprof, RGP, and ATT now cover gfx1151 well at the aggregate and trace level. The model is not meant to replace them or to fit their totals. It is meant to represent the mechanisms that produce those totals and that the tools cannot observe directly:
- per-cycle scheduler arbitration among eligible waves, priority, and clause locking
- operand-collector behavior and VGPR-bank conflicts, including VOPD pairing constraints
- MSHR, miss-queue, and request-queue occupancy and ages
- MALL set/way state, coherent-station probes, and CPU/GPU interference
- GCEA/SARB per-client arbitration and DRAM bank/row behavior
- hidden structural hazards such as operand read ports, writeback ports, branch, and instruction buffer
- per-wave critical paths beyond ATT's limited SIMD/SE and buffer scope
- counterfactual kernels, schedules, and configurations that do not exist on hardware
- clock/power/DVFS state and its separation from microarchitecture

The working rule is: use rocprof/RGP/ATT to constrain and validate. Use the model to explain and explore. A total-time match with the wrong wait reasons, cache levels, or queue occupancies is not a validated model.

## Hardware specification used by the model

AMD's GPU specifications table and the RDNA 3.5 ISA give the following gfx1151 values:

| Resource | gfx1151 value | Source / note |
|---|---|---|
| CUs / WGPs / shader arrays | 40 CUs, 20 WGPs, 2 shader arrays | AMD GPU specifications |
| SIMD organization | 4 SIMD32 per WGP (2 CUs per WGP, 2 SIMD32 per CU) | ROCm Compute Profiler RDNA3/WGP docs |
| CU internals | The two SIMD32 of a CU share one path to memory. 1xSIMD64 mode issues a wave64 in one cycle. 2xSIMD32 dual-issue mode pairs a "Float-or-Int" SIMD32 with a "Float" SIMD32 for VOPD. The transcendental unit is SIMD8. WMMA decomposes into 32 dot2 passes (F16/BF16/I8) or dot4 passes (I4) per SIMD32. gfx1151 ATT shows one-cycle WMMA issue into a ~4-entry per-SIMD post-issue FIFO and ~32.8-33.6 aggregate cycles per WMMA from eight down to one wave per SIMD | RDNA 3.5 ISA section 1.2. AMD RDNA3 CU block diagram (PC Watch slides, via Coelacanth's Dream). gfx1151 ATT |
| Wavefront | wave32 native. wave64 supported and issued as two wave32 passes for VALU/VMEM | RDNA 3.5 ISA section 2.1 |
| Wave slots | 16 per SIMD | AMD GPUOpen occupancy material (RDNA2+) |
| Development machine probe | `rocminfo` reports 40 CUs, 2 SIMDs per CU, 2 shader engines, 32 waves per CU, 128 B cache lines, 2.9 GHz maximum clock | `rocminfo` on the development machine |
| VGPR file | 768 KiB per WGP, 1536 VGPRs per lane, 49,152 lane-dwords per SIMD. Allocation blocks of 24 for wave32 | AMD GPU specifications. RDNA 3.5 ISA |
| SGPR file | 32 KiB per WGP (6,784 modeled words) | AMD GPU specifications |
| LDS | 128 KiB per WGP, 64 KiB maximum per work-group, 64 banks in two 32-bank partitions, each partition serving a pair of SIMD32s. Each bank is a 512x32-bit two-port 1R/1W RAM | RDNA 3.5 ISA sections 1.2.2.1 and 12 |
| L0 vector | 32 KiB per CU (two per WGP) | AMD GPU specifications. RDNA 3.5 ISA |
| L0 scalar | 16 KiB | AMD GPU specifications |
| L0 instruction | 32 KiB | AMD GPU specifications |
| Graphics L1 (GL1) | 256 KiB per shader array | AMD GPU specifications. Chips and Cheese |
| GL2 (L2) | 2 MiB | AMD GPU specifications. ROCm Compute Profiler. Current builder |
| MALL / Infinity Cache | 32 MiB, memory-side at the coherent stations | AMD GPU specifications. Chips and Cheese |
| Memory | 256-bit LPDDR5X-8000, 256 GB/s theoretical, about 221-234 GB/s measured | AMD/community. shisa-ai gfx1151 roofline |
| Clocks | 1.5 GHz base, 2.9 GHz boost. APU power modes and CPU/GPU sharing make clocks workload-dependent | AMD product data. Chips and Cheese. Strix Halo HomeLab |
| VALU peak rates | 128 FP32 FLOPs/CU/cycle single-issue (two wave32 FMAs, one per SIMD32), 256 with VOPD, 512 FP16 packed. FP64 at 1/32 rate | ROCm Compute Profiler RDNA3 roofline table |
| Front end | 128 B instruction-cache lines (64 B on gfx10), hard clauses of at most 32 instructions (63 on gfx10). gfx11.5 compiler-visible hazards: VOPD interlock on same-parity X/Y sources, required export priority (`s_setprio` around exports), SALU float, DPP src1 SGPR. The gfx11.0 VALU-transcendental use hazard is fixed | LLVM `GCNFeatures.td` (`FeatureInstCacheLineSize128`, `FeatureMaxHardClauseLength32`, gfx11.5 feature set) |

RDNA 3.5 keeps the RDNA 3 SIMD. AMD's Strix Point material lists the changes outside the execution core: texture sampler rate, point-sampling acceleration, interpolation and comparison rate doubling, raster sub-batching, LPDDR5-aware memory management, and compression. Execution-core microbenchmarks measured on gfx1100 therefore transfer to gfx1151. Memory-subsystem measurements do not.

Current model gaps relative to this hardware table are tracked in `timing-infrastructure.md`.

## What rocprof/RGP/ATT provide and what they do not

On the development machine, `rocprofv3-avail list --pmc` (and `rocprofv3 --list-avail`) reports gfx1151 and lists 477 counters (including derived `_sum` counters). Representative groups:
- scheduler/stalls: `SQ_WAIT_ANY`, `SQ_WAIT_INST_ANY`, `SQ_WAIT_INST_VALU`, `SQ_WAIT_INST_VMEM`, `SQ_WAIT_INST_LDS`, `SQ_WAIT_INST_SCA`, `SQ_WAIT_DELAY_ALU`, `SQ_WAIT_CNT_VMVS`, `SQ_WAIT_CNT_LGKM`, `SQ_WAIT_BARRIER`, `SQ_WAIT_IFETCH`
- instruction mix: `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_VALU_DP`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_SALU`, `SQ_INSTS_SMEM`, `SQ_INSTS_LDS`, `SQ_INSTS_FLAT`, `SQ_INSTS_VMEM`, `SQ_INSTS_BRANCH`
- waves/occupancy: `SQ_WAVES`, `SQ_WAVE_CYCLES`, `SQ_BUSY_CYCLES`, `SQ_ITEMS`, `SPI_CSN_WAVE`, `SPI_BUSY`, `GRBM_GUI_ACTIVE`
- GL0/TCP: `TCP_REQ`, `TCP_REQ_READ/WRITE`, `TCP_REQ_MISS`, `TCP_TCP_LATENCY`, `TCP_PENDING_STALL_CYCLES`, `TCP_DATA_FIFO_STALL`, `TCP_GL1_TCP_BACK_PRESSURE`, `TCP_TA_REQ_STALL`
- GL1: `GL1C_REQ`, `GL1C_REQ_MISS`, `GL1C_BUSY`, `GL1C_CYCLE`, `GL1C_STALL_GL2_GL1`, `GL1C_LFIFO_FULL_STALL`, `GL1C_GL2_REQ_READ_32B/64B/128B`
- GL2: `GL2C_HIT`, `GL2C_MISS`, `GL2C_BUSY`, `GL2C_CYCLE`, `GL2C_EA_RDREQ_32B/64B/96B/128B`, `GL2C_EA_WRREQ_64B`
- GCEA/DRAM: `GCEA_SARB_BUSY`, `GCEA_SARB_STALLED`, `GCEA_SARB_STARVING`, `GCEA_RDRAM_REQ_PER_CLIGRP`, `GCEA_WDRAM_REQ_PER_CLIGRP`, `GCEA_RDRAM_CHAINED_REQ_PER_CLIGRP`, `GCEA_RDRAM_SIZE_REQ`, `GCEA_RDRAM_NUM_BANKS_VLD`, `GCEA_PRB_REQ`, `GCEA_RRET_VLD`, `GCEA_WRET_VLD`
- LDS: `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_UNALIGNED_STALL`, `SQC_LDS_ADDR_CONFLICT` (counter semantics validated by the LDS fragment probe)

ATT is trace-only on gfx1151 (no perfcounter streaming on Navi), but AMD documents it as strongest validated on gfx1151/1153. It provides near-cycle-accurate instruction tracing, exact wave execution paths, and wave scheduling/stall timing. RGP supports RDNA3.5 counter collection on recent drivers. UMR can dump active wave state and registers. Infinity Fabric `DATA_BW` counters can expose traffic at CS/UMC endpoints, but the Strix Halo instance IDs are undocumented and must be mapped with controlled traffic experiments.

What remains invisible or only aggregate:

| Hidden mechanism | Tool limitation | Model contribution |
|---|---|---|
| Scheduler arbitration | Aggregate wait reasons and sampled timelines | Per-cycle candidate set and arbitration policy |
| Operand collector / VGPR banks | No direct operand-bank counters | Four banks with caches, read-port conflicts, VOPD eligibility |
| MSHR/queue occupancy | Stall counters, not entries or ages | Per-bank queue allocation/free and backpressure |
| MALL/CS state | No MALL-specific PMCs. `GCEA_PRB_REQ` is aggregate | Sets/ways, hits/misses, probes, CPU interference, bypass policy |
| GCEA/SARB arbitration | Busy/stalled/starving percentages | Per-client QoS, priority, bank/row locality |
| Hidden structural hazards | Often bucketed as generic waits or missed | Explicit ports, buffers, decode, register-file bandwidth |
| Causal critical path | ATT scope/buffer limits. Counter correlations | Every wave/instruction/queue entry with deterministic replay |
| Counterfactuals | Hardware measures only existing configurations | Change one mechanism or schedule |
| Clock/power/DVFS | Sampled clocks, not cycle-level power state | Explicit clock/power state or cycle-normalized runs |
| Counter errata | Some counters are zero, emulated, or nondeterministic | Cross-check against mechanism-level predictions |

## Beyond-ISA behaviors and the best sources

| Behavior | First-principles source | Hardware validation on gfx1151 |
|---|---|---|
| Wave issue, eligibility, VOPD dual issue, clauses, delay_alu, depctr | RDNA 3.5 ISA sections 2.1, 7.6, 7.9, 12, and the `s_clause`/`s_delay_alu`/`s_waitcnt_depctr` sections. AMD patent US20240168719A1/US12299413B2 (dual VALU, operand banks, result buffer). AMD patent EP3803583B1 (multi-kernel wavefront scheduler). AMD's compilers as hardware specifications: LLVM `GCNHazardRecognizer.cpp`, `AMDGPUInsertDelayAlu.cpp` (VALU_MAX 5, TRANS_MAX 4, SALU_CYCLES_MAX 4 encodable slots), `SIInsertHardClauses.cpp`, `GCNFeatures.td`, and Mesa `README-ISA.md` (VALUPartialForwardingHazard with its 3/5-VALU window, VALUMaskWriteHazard, LDS-direct hazards). Each hazard entry gives the trigger pattern and the mitigation. The cycle cost is the probe | ATT issue timelines. RGP instruction timing. `SQ_WAIT_INST_*`, `SQ_WAIT_DELAY_ALU`, `SQ_INSTS_DUAL_VALU_WAVE32`. Instruction-cost loops that vary the producer-to-consumer distance for each hazard |
| Scoreboards and wait counters | ISA VMcnt/VScnt/EXPcnt/LGKMcnt definitions and return ordering. AMD patent US11074075B2 (wait instruction). AMD ROCm Optimization Guide (long/short scoreboard). LLVM `AMDGPUWaitSGPRHazards.cpp` inserts `s_waitcnt_depctr` waits on `va_sdst`, `va_vcc`, and `sa_sdst` for VALU-to-SGPR/VCC producers (`v_readfirstlane`, `v_writelane`, `v_cmp`). These forwarding paths have their own latencies, distinct from `va_vdst`, and the current scheduler treats them as satisfied | `SQ_WAIT_CNT_VMVS/LGKM`, `SQ_WAIT_ANY`. ATT wait intervals. Dependent/independent consumer loops with the consumer moved one instruction at a time |
| VMEM and compute-load overlap | ISA VMEM VGPR-read scheduling, flat dual-path and "only sensible wait is zero", load clauses, write-combining/atomic/write-ack path. AMD patent US11507522B2 (memory request priority). ACO scheduler windows. NaviSim 50-stage VMEM pipeline. Cross-wave return order: AMD's Navi 4 deep dive (A. Pomianowski) states that RDNA 3 enforced a strict in-order data return in which a later request could not pass an earlier one, and that RDNA 4 added out-of-order queues for requests from different shaders. Chips and Cheese demonstrated the consequence on RDNA 3: a wave's `s_waitcnt vmcnt` waits for other waves' earlier requests, and a wave with k independent loads per iteration advanced exactly k accesses per pointer-chase step of a co-resident wave. Rocjitsu's RDNA3.5 counter model agrees: a partial VMcnt wait retires reads in issue order across writeback classes, VMEM counter capacity 63, FLAT occupies both the VMEM and LDS positions even with empty EXEC. This shared in-order completion queue is the mechanism behind the slow `>4`-active-load-wave regime observed in `load_wmma_dualwave_scheduler` | `TCP_TCP_LATENCY`, `TCP_PENDING_STALL_CYCLES`, `TCP_GL1_TCP_BACK_PRESSURE`, `GL1C_STALL_GL2_GL1`, `GCEA_SARB_*`. ATT timelines. Load-use probes. Wave X (k independent L0-hit loads per iteration) against wave Y (pointer chase) placed on the same SIMD, the same CU, the other CU of the WGP, and another WGP: the X:Y access ratio gives the queue scope. Partial waits after a miss give the drain order. `SQ_VMEM_BUS_STALL`, `TA_ADDR_STALLED_BY_TC_CYCLES`, `TCP_PENDING_STALL_CYCLES` against the number of outstanding loads give the depth. `overload_latch_probe` gives the latching |
| LDS organization and conflicts | ISA 1.2.2.1 and 12: 128 KiB/WGP, 64 banks in two 32-bank partitions, 64 KiB/WG, two-port banks, 1-cycle wave32 conflict-free, up to 64 cycles with conflicts, in-order LDS. CU vs WGP modes. `lds-fragment-probe.md` measured 8/16/32-lane phases, per-phase broadcast coalescing, `28/14/7`-cycle unaligned penalties, two-partition placement (64 KiB per CU half), and WMMA/VOPD/LDS issue holdoffs (`18/16/6` cycles), all matching hardware slopes and PMC/LDS counters (`268` cycle cells / `573` PMC checks pass) | `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_UNALIGNED_STALL`, `SQ_WAIT_INST_LDS`, `SQ_INST_CYCLES_LDS`. Conflict/bandwidth loops and fragment pitch sweeps |
| Memory hierarchy | AMD GPU specifications. ROCm Compute Profiler gfx1151 memory chart (TCP -> GL1 -> GL2 -> GCEA). Chips and Cheese (2 shader arrays, 256 KiB L1/array, 2 MiB L2, 32 MiB MALL, 16 UMC/CS, CS probes) | `TCP_*`, `GL1C_*`, `GL2C_*`, `GCEA_*`. Pointer chasing. Fabric `DATA_BW` counters |
| Cache policy | ISA cache-control tables for GLC/SLC/DLC, no-allocate/streaming hints, `llc_noalloc`/`llc_stream`. MALL is memory-side and CPU traffic does not use it | cache-hint variants of pointer chasing and streaming loops. `GL2C_HIT/MISS`, `GCEA_PRB_REQ` |
| WMMA | ISA section 7.9 and 7.9.1 (WMMA scheduling: dependent WMMA nop/VALU rules, D/A/B overlap, D-as-C stalls). AMD Matrix Instruction Calculator (throughput, registers, co-execution). GPUOpen WMMA on RDNA3. LLVM's `fixWMMAHazards` gives the D-to-A/B overlap rule. gfx1151 ATT gives the actual pipe behavior: one-cycle issue, ~4 in-flight FIFO entries, C-reuse forwarding, and ~32.8-33.6 aggregate cycles per WMMA across eight to one waves per SIMD | ATT scheduling intervals. Instruction-count and stall counters. No dedicated WMMA roofline counter in ROCm Compute Profiler for gfx1151 |
| Fetch, prefetch, branch | ISA: 256 B end padding, 1-3 line prefetch distance, `s_set_inst_prefetch_distance`, clause rules. NaviSim pipeline methodology. Upstream's gfx942 model (32 B blocks, two per wave, 20-cycle redirect, 8-line prefetch) is the template for the object, not its numbers. On gfx1100 a lone wave stalls about 475 cycles when it first touches a 128 B code line (wavewait `icache.s`) | `SQC_ICACHE_HITS/MISSES`, `SQC_ICACHE_INFLIGHT_LEVEL`, `SQ_WAIT_IFETCH`. Code-fetch-latency loops. ATT |
| Occupancy and allocation | ISA VGPR allocation blocks (24 for wave32 with 1536 VGPRs/SIMD), 32 workgroups/WGP, 1024 work-items/WG, single-wave barrier bypass. AMD GPU specifications | `SQ_WAVES`, `SQ_WAVE_CYCLES`, `SQ_BUSY_CYCLES`, VGPR/SGPR/LDS occupancy panels |
| Dispatch and launch | NaviSim empty-kernel/multi-kernel methodology. Upstream MI300X per-XCD dispatch calibration as a method example | `SPI_CSN_WAVE`, `SPI_BUSY`, `CPC_*`, `SQ_WAVES`. Empty-kernel sweeps |
| Clocks and power | APU power modes, CPU/GPU power and LPDDR sharing. 1.5 GHz base / 2.9 GHz boost. 55/85/120 W behavior. Chips and Cheese "Latency Testing is Hard": RDNA 3 lowers the Infinity Fabric clock when few requests are outstanding, so unloaded latency measurements do not represent loaded kernels. Strix Halo's GPU has a 512 B/cycle path to the interconnect at 2 GHz FCLK (8 Infinity Fabric endpoints at 64 B/cycle), about 1 TB/s from the 32 MiB MALL, and a software-controllable MALL policy that some host-allocated buffers bypass | `amd-smi`/`sqg_refclks`/cycle counters. Sustained-load clock telemetry. `power_dpm_force_performance_level` at `profile_standard` for counter collection |

### Attention-shaped evidence from the FeatherAttn plan

The attention assembly-generator plan provides the following gfx1151 measurements. They are attention-shaped evidence, not general constants, but they directly change the priority of the timing mechanisms.

| Behavior | FeatherAttn measurement | Implication for the timing model |
|---|---|---|
| VMEM issue port | About 4-5 cycles per `global_load_b128` per CU, flat from 1 to 8 waves (`~30.1` cycles/load at 8 waves on one WGP = `~3.76` WGP cycles/load across two CUs). Two interleaved VALU ops add about 0.16 ns | The current model still has one WGP-wide VMEM unit. High-depth 8-wave bursts overpredict. Two per-CU ports remain deferred to the cache-hierarchy/port work |
| Per-wave in-flight VMEM tracker | Knee at about 6-8 loads per wave in attention-shaped staging. Pure single-WGP burst and partial-`vmcnt` sweeps overlap through 16 loads without a hard single-wave stall | Measure burst depth through 32/64 loads and mixed traffic (`load-use-delay-probe.md`). Model the per-wave limit and counted waits. Do not reuse MI300X's 13 |
| WMMA/VALU co-issue | The register probes and ATT separate C-reuse, distinct-operand VGPR reads, VALU co-issue, and the eight-entry post-issue credit FIFO (`wmma-dualwave-scheduler.md`). All 54 steady-state cells pass within 2.02% on `SQ_BUSY_CYCLES` (`<=1.06%` on Study 1 and D-to-A/B, `<=2.02%` across the 1- and 4-wave `K=0..32` VALU/VOPD sweep) | Validate LDS-fed WMMA fragment bandwidth and VOPD same-bank VGPR conflicts in their dedicated probes before transferring register-only throughput to GEMM/attention |
| LDS fragment access | 1 KB read per WMMA for 512 B of data because lanes 16-31 duplicate lanes 0-15. Duplicate lanes are not merged across phases. Within-phase broadcast coalesces. 234 GB/s at good pitch, 46 GB/s at 16 B-misaligned or >=256 B power-of-two pitches. `lds-fragment-probe.md` reproduces good/bad pitch slopes, depth-1/depth-2 `lgkmcnt` spacing, WMMA-fed fragment timing, and CU-vs-WGP grid-40 conflict scaling within the 7% gate (one `+7.21%` / `+4.06` cycle residual at `m33`) | Model fragment access shape, lane duplication, pitch, CU versus WGP mode, and the two 32-bank halves, not only bank conflicts |
| Staging load waves | Four load-issuing waves are optimal for attention-shaped staging, with no cliff beyond four | The synthetic more-than-four-load-wave cliff is probe-specific. Treat the shared completion queue as a mechanism to test per shape, not a global threshold |
| Issue policy | One instruction per SIMD per cycle, including single-wave back-to-back issue. Wave32 VOPD occupies one issue slot for two bank-compatible VALU ops. `IssueRotation` (one SIMD every four cycles) is a gfx942/MI300X measurement and stays off for gfx1151 | RDNA3.5 decoders pass through in the issue cycle. The MI300X two-cycle `isFastVALU` penalty is off this path. The model has 1-cycle single-wave issue and a shared post-issue SIMD FIFO |

| Barrier and de-phasing | Lock-step staging creates VMEM contention. De-phasing can reduce it. gfx1151 has no `s_barrier_signal`/`s_barrier_wait`, but has `s_sleep`/`s_wakeup`. `lds-fragment-probe.md` measured `s_barrier` active stage `4`, base release `9` + SIMD/wave-slot fanout, and post-release wake `2W`. Synchronized masks within `2` cycles and skewed/producer-consumer slopes within `5%`. Adaptive VCC/EXEC conditional branches wait on scalar ALU results | Model barrier cost and skew, plus producer/consumer synchronization and static de-phasing. Adaptive branch wait is implemented for RDNA 3.5 |
| Priority, clauses, sleep/wakeup | `s_setprio`, `s_clause`, `s_sleep`, and `s_wakeup` are available and material to the schedule | These are gating attention mechanisms, not optional diagnostics |
| Async copy | No `global_load_lds` or `buffer_load ... lds`. Global to LDS goes through VGPRs | Staging is VMEM-port limited and register-sensitive. Do not model a CDNA async-copy path |
| Clock state | DPM varies with workload class (about 0.8 GHz pure VALU, 2.4-2.6 GHz WMMA/LDS) | Use paired, same-window measurements and record clocks. Compare cycles or same-clock state |
| Ceilings | Register-only WMMA 54.0-54.4 TFLOPS. LDS-fed ceiling about 40. Shipped kernel 31-35. Depth-2 target 38-40 | These are attention milestone validation targets and explain why LDS/VMEM overlap outranks arithmetic reduction |

The priority consequence is explicit: before attention, the model must close the per-CU VMEM issue port and per-wave tracker, LDS-fed WMMA fragment bandwidth, WMMA/VALU wave scaling, barrier/de-phasing, and L2/MALL/LLC gates. The external matmul milestone should validate the LDS-fed WMMA and staging path first. The overload-latch probe remains a diagnostic. Its synthetic threshold is not a prerequisite for either milestone.

### LDS and barrier calibration from `lds-fragment-probe`

- Geometry and timing: two `64 KiB` / `32`-bank halves selected by allocation offset. Wide accesses split into 8-lane (`b96/b128`), 16-lane (`b64`), or 32-lane (`b32/b16/b8`) phases. Conflict rounds = maximum bank multiplicity per phase. Broadcast coalesces repeated load words within a phase. Stores do not coalesce. Unaligned penalties are `28/14/7` cycles for `b128/b64/b32`. LDS return latency is `28` cycles plus phase/unaligned duration, stores add `2` cycles, and wide per-wave return spacing is `6` (load) / `5` (store) cycles. `s_barrier` spends `4` active cycles before barrier wait and releases after base `9` cycles plus active-SIMD/co-resident-wave fanout. Post-release wake adds `2 * maxWavesPerSIMD`.
- Cross-mechanism interlocks: a WMMA result writeback blocks that wave's LDS issue for `18` cycles after completion. A VOPD blocks same-SIMD LDS issue for `16` cycles. An LDS load blocks that wave's VALU issue for `6` cycles. RDNA 3.5 VCC/EXEC conditional branches wait on the producing scalar ALU result.
- Course evidence: single-wave latency/width and `lgkmcnt(K)` burst curves. Conflict/broadcast/half-dup/unaligned sweeps. Two-partition placement and CU-vs-WGP grid-40 probes. WMMA fragment pitch/depth and WMMA-fed bursts. `s_barrier` masks/skew/producer-consumer and CU-mode PC timings. Hardware PMC wait/LDS counters matched `573` checks with `0` failures. Documented residual: `s3_frag_ld_d1_p144_m33` `+7.21%` (`+4.06` cycles) from two-wave same-SIMD VOPD/VALU phase coupling.

## gfx942 vs gfx1151: why the MI300X model is not portable

| Aspect | gfx942 / MI300X / CDNA3 | gfx1151 / Strix Halo / RDNA 3.5 | Modeling consequence |
|---|---|---|---|
| Topology | 304 CUs, 8 XCDs, 38 CUs/XCD, discrete HBM | 40 CUs, 20 WGPs, 2 shader arrays, single APU | Per-XCD dispatch/L2/MALL and cross-XCD traffic have no gfx1151 equivalent |
| Wave/execution | Wave64, MFMA/AGPR | Wave32-native, wave64 as two passes, WMMA and VOPD | Issue width, scoreboard pressure, transactions per instruction, and matrix pipelines differ |
| Issue | Upstream measured 4-cycle rotation, two simple VALU per SIMD turn | Per-SIMD issue, VOPD dual issue, clauses/delay_alu/depctr. IssueRotation off | Do not port IssueRotation/VALUIssueOverlap/UniformVALUCycles or 4-cycle wave issue |
| VMEM issue and tracker | One load per CU per quad-cycle in the gfx942 study. Per-wave knee about 13 `dwordx4` | VMEM port and per-wave tracker measured separately | Model a per-CU VMEM port and per-wave tracker. Do not reuse gfx942 queue depths or a load-only threshold |
| Matrix | MFMA 32x32x8 and related, AGPR file | WMMA 16x16x16, VGPR operands, WMMA runs on VALU with a wave-dependent issue interval and VALU co-issue | MFMA timing and occupancy are irrelevant. WMMA needs a wave-count-dependent issue model |
| LDS | 64 KiB/CU, wave64 phases, upstream 44-cycle return estimate | 128 KiB/WGP, 64 banks in 2x32 partitions, CU/WGP modes, wave32. Fragment reads duplicate lanes and are pitch-sensitive | Capacity, bank service, phase groups, transport, fragment shape, and allocation differ |
| Caches | 256 MiB MALL, 32 MiB L2 total (4 MiB/XCD), HBM3 | 32 MiB MALL, 2 MiB L2, 256 KiB L1/SA, 32 KiB L0V/CU (64 KiB/WGP) | MALL/L2 capacity and hit behavior differ by roughly an order of magnitude |
| DRAM | 192 GiB HBM3, ~5.3 TB/s, fixed DRAM clock | 256-bit LPDDR5X-8000, shared with CPU, much lower bandwidth | gfx942 DRAM latency/bandwidth values are unusable |
| Memory mapping | Discrete VRAM, page migration, xGMI/PCIe | GPUVM/GTT unified system memory, CS probes for CPU coherency | Page migration/HBM models do not apply. CPU contention and coherence traffic must be modeled |
| Memory ordering | vmcnt/lgkmcnt/expcnt. No cross-wave coupling modeled | vmcnt/vscnt/lgkmcnt/expcnt with in-order cross-wave retirement through a shared queue (removed in RDNA 4) | Needs a shared, in-order VMEM completion queue with per-wave tagging in front of the wait counters. The MI300X CU has no such object |
| Clocks | Fixed 1680 MHz MI300X preset | 1.5 GHz base / 2.9 GHz boost, DVFS and APU power budgets | Cycle model must be separated from clock/power model |
| Dispatch | Per-XCD work-group/wave throughput | SPI/CPC over 20 WGPs, wave32 doubles wave count | Do not reuse per-XCD values |
| Fetch/branch | 32 B blocks, 2 blocks/wave, 16-cycle interval, 20-cycle taken branch, 8-cycle SCC wait, 8-line prefetch | 128 B L0I lines, hard clauses of at most 32 instructions, 1-3 line prefetch distance, 32 KiB L0I, RDNA branch/clause behavior | Fetch model and parameters must be re-derived |
| Async copy | `global_load_lds_*` and `buffer_load_dword ... lds` on CDNA3 | RDNA3.5 MUBUF/FLAT tables expose no LDS bit. LLVM reports buffer-load LDS unavailable on gfx11/gfx12 | CDNA async-copy patterns and timing do not transfer |
| Tooling | ATT full (trace + perfmon streaming) | ATT trace-only. RGP counters. No MALL-specific PMCs | Validation must combine trace, PMC, RGP, fabric, and UMR |

## Methodologies from upstream MGPUSim/NaviSim to adopt

- Exact hardware reference with provenance and clock control. Upstream's release calibration records compiler revision, ROCm version, clock cap, timer, plan hash, collection dates, 7 fresh-process repetitions, medians, and dropped/outlier handling. MI300X uses a 1680 MHz cap and 1 GHz DRAM. For gfx1151, record power mode and clock/power telemetry and prefer GPU cycle counters to wall time.
- Benchmark-fidelity audit. `run_sweep.py` calibrates only faithful ports and documents omitted benchmarks, unsupported parameters, and kernel differences. Do not calibrate against a different kernel or an un-simulated swept parameter. The Feather harnesses' bit-for-bit checks are the functional foundation.
- Microbenchmark ladder. NaviSim uses seven microbenchmarks: empty kernel (workgroup dispatch), multi-kernel launch, single-thread loop (pipeline depth), multi-thread loop (throughput), random/linear pointer chasing (cache sizes/latencies), and memory copy (bandwidth). MGPUSim adds hand-written `instruction_cost` and `loop_wait` loops. Extend this for gfx1151 with VOPD pairs, clauses, delay_alu, depctr, WMMA dependency chains, LDS partitions/modes, MALL-resident vs cold DRAM, and CPU contention.
- Slope regression with free intercept and held-out cases. Upstream fits steady-state slopes over multiple iteration counts with a free intercept, gates LDS slopes at 5%, and validates on held-out configurations. This separates fixed launch/dispatch cost from per-iteration cost.
- Mechanism-level changes with counter evidence. Upstream PR #380 measured issue rotation/VALU overlap/uniform f64/branch gap with `SQ_BUSY_CYCLES` and instruction-cost loops. PR #385 modeled block fetch, SCC-to-branch, prefetch, and CPI attribution. PR #386 modeled redirect-first fetch, unlimited special issue, and two fast VALU per SIMD turn. PR #379 modeled LDS bank phases, SIMD-pair transport, replay, and completion, reaching 1.39% mean and 3.11% max slope error. PR #276 modeled MALL, per-XCD L2, huge pages, and cache set-index hashing after finding three latency knees. PR #369 calibrated per-XCD dispatch throughput and validated on held-out empty-kernel configurations.
- One variable at a time. gpu_benchmarks issue #203 was written when the compiled throughput loops waited longer after their branch than the hand-written `instruction_cost` loop and the cause could not be isolated because the loops differed in several ways at once. Its fix is the template: a kernel family that changes one thing relative to a reference loop (loop-head alignment, position of the loop control, SGPR instead of VGPR operands, two opcodes, not-taken branches, `s_branch` to the next instruction, scalar count, waves per SIMD), with the `ops_per_iter` sweep retained. Counters split the result into issue and wait before any model is written: the empty loop's 32 cycles were shown to be three instructions at 4 cycles plus 20 cycles of wait (`SQ_WAVE_CYCLES - SQ_ACTIVE_INST_ANY`). The first attempt that skipped this step (mgpusim #375) was closed when `instruction_cost` refuted it.
- Thread traces against simulator issue times. PR #386 used `rocprofv3 --att` per-wave issue stamps to infer the fetch order and the issue rules that no timing sweep could separate. The same comparison is available on gfx1151 because ATT works there. wavewait's cause rules are a reference for reading a trace: a charged wait of 8 cycles or less is `issue`, 150 or more on an instruction that starts or crosses a 128 B code line is `fetch`, and a gap in which another wave of the traced SIMD issued in at least half the cycles is `issue wait`.
- Honest error accounting. `plot_calibration.py` reports MAPE and sMAPE over the shared points excluding the anchor, Spearman and Kendall rank fidelity across benchmarks, the geomean ratio k per figure, and the residual spread geo-sigma after a single global factor. Each upstream PR carries a "not explained, not verified" section.
- Instrument intermediate quantities. Upstream records milestones (kernel/data/fetch/branch), wavefront-state breakdowns, scheduler population, SIMD busy time, CPI stacks, per-CU timing specs, and raw SQLite metrics. Mirror hardware counters with simulator counters of the same semantics and compare them directly.
- Determinism, checkpoints, and contracts. Akita v5's pure state, checkpointing, modeling contract tests, and deterministic metric comparisons make calibration reproducible. Use checkpoints to compare mid-kernel simulator state with UMR/ATT.
- NaviSim is the closest prior art. It is a cycle-level RDNA simulator built on Akita, uses seven microbenchmarks to reverse-engineer undocumented parameters, models a multi-stage DCU pipeline and a 50-stage vector-memory path, and validates at 9.92% average error on RX 5500 XT/W6800. It explicitly does not model CLAUSE or L0 flush, which gfx1151 needs. Two of its warnings apply directly: porting the GCN3 parameters to RDNA without re-deriving mechanisms gave up to 318% error on BICG, and some parameters (network versus L2 latency) cannot be separated by microbenchmarks, so the model must choose a decomposition and state it.
- Measurement caveats on this APU. ATT traces the first dispatch of a kernel, which is cold (wavewait measured 46k cycles cold against 39k warm for the same saxpy on gfx1100). Use `--kernel-iteration-range` to trace a warm dispatch. Long traces can contain context-switch save/restore packets (`SQ_WAVES_SAVED`/`SQ_WAVES_RESTORED`, CWSR). `s_delay_alu` is never traced and `s_clause` sometimes appears as an IMMEDIATE packet, so a trace walk must tolerate untraced instructions. Community tools that tried to fit constants without a cycle-stepped scheduler failed off-fit (wavewait `docs/W7-blocked.md`: sync 16/30, gemm 18/59), which is the same lesson as the dropped probe-fitted constants in this branch.

## First-principles experiments for gfx1151

- Pointer chasing from 4 KB to 128 MB, linear and random, with and without cache hints. Use >64 MB for cold DRAM because the 32 MiB MALL makes small working sets look faster than DRAM.
- LDS conflict-free and N-way conflict patterns, 32/64/128-bit, wave32/wave64, CU/WGP mode. Add the attention fragment shape: duplicate lanes, pitch, CU/WGP mode, and fragment sharing. Measure `SQC_LDS_IDX_ACTIVE`, `SQC_LDS_BANK_CONFLICT`, `SQ_WAIT_INST_LDS`, and ATT issue times. Port the wavewait gfx1100 probes that already isolate these rules: `gap_bank.s` (b32 loads at lane strides 1 to 32 dwords), `lds_depth.s` (12 back-to-back loads then stores, so the issue stall shows the request-queue depth), `lds_mix.s` (stores and loads of mixed width from four waves tying at the LDS unit), `hunt_ds_wide.s` (b128 and b64 bursts), `barrier.s` (six barrier-release cases).
- Empty/chained/independent VALU and VOPD pairs with allowed and disallowed VGPR-bank pairings. `s_delay_alu` with VA_VDST variants. Clause lengths. Specials. `s_setprio`. Port the wavewait `bank.s` groups for per-op VALU latency and forwarding (forwarded versus non-forwarded sources, VGPR bank parity, `v_mov` with and without a VGPR read, int chains, `v_cmpx` then VALU, VOPD consumers) and `gap_trans.s` for the SIMD8 transcendental unit. Measure each dependency counter separately by moving the consumer one instruction at a time: `va_vdst` behind a VALU, `va_sdst` behind `v_readfirstlane`/`v_writelane`, `va_vcc` behind `v_cmp`, `sa_sdst` behind a SALU write.
- Load-use: dependent vs independent consumers, outstanding-load depth, load clauses, store/atomic acknowledgement, flat vs global, scratch, and multi-wave occupancy. Measure `TCP_TCP_LATENCY`, `TCP_PENDING_STALL_CYCLES`, `SQ_WAIT_CNT_VMVS`, and ATT.
- Cross-wave VMEM return order: the Chips and Cheese wave X / wave Y test on gfx1151. Wave Y pointer-chases a working set larger than the MALL. Wave X issues k independent L0-hit loads per iteration, waits, and counts its iterations until Y sets a flag in LDS. Vary k and place the two waves on the same SIMD, the same CU, the other CU of the WGP, and another WGP, using the placement masks. The X:Y ratio, the effect of a partial `s_waitcnt vmcnt(n)` after a miss, the knee where the next load cannot issue (`SQ_VMEM_BUS_STALL`, `TA_ADDR_STALLED_BY_TC_CYCLES`), and the `overload_latch_probe` phase transition together fix the scope, order, depth, and latching of the shared completion queue.
- VMEM issue port and per-wave tracker: load-only loops at 1-16 waves and 1-32 loads per wave with `global_load_b128` and `buffer_load_b128`, with and without interleaved VALU. Sweep `s_waitcnt vmcnt(N-1)` to find the knee. Target the per-CU loads/cycle and the per-wave in-flight depth.
- Barrier/de-phasing and synchronization: lock-step versus deliberately skewed wave start, `s_setprio` loop/epilogue policies, clause lengths 0/1/4/none on LDS/global pairs, and `s_sleep`/`s_wakeup` producer-consumer rings versus barriers. Target barrier cost versus waves and skew, clause issue-slot loss, and sync-mode cost.
- Attention-shaped staging: the staging loop with eight waves staging a 16 KiB K tile into LDS, a barrier, then four WMMAs per wave from LDS, at 1-8 load waves. Confirm the optimum and test whether the shared completion queue, priority, and de-phasing change it. This is the bridge between the microkernels and the matmul/attention milestones.
- WMMA/VALU co-issue: the dependent/independent, VOPD, and VOP2 ratio sweeps are complete at 1 and 4 waves/SIMD. The linear one-cycle cost holds within 2.31% at 4 waves. Extend with `v_exp_f32`/`v_exp_f16` and isolate the one-wave `K>=8` periodic admission stall.
- Fetch/branch: code bodies from 4 KB to 512 KB, loop heads at different offsets within the 128 B instruction line, taken/not-taken branches, prefetch distance 1/2/3. Measure `SQC_ICACHE_HITS/MISSES`, `SQC_ICACHE_INFLIGHT_LEVEL`, `SQ_WAIT_IFETCH`. The wavewait `icache.s` and `gap_loop.s` probes show the two cases that separate an on-demand fetch from a prefetch that completed during a long wait.
- Dispatch: empty and multi-kernel launches across grid/block sizes. `SPI_CSN_WAVE`, `SPI_BUSY`, `CPC_*`, `SQ_WAVES`.
- CPU-GPU interaction: concurrent CPU bandwidth and GPU streams. Fabric `DATA_BW`, `GCEA_PRB_REQ`, `GCEA_SARB_STALLED`, MALL-resident vs >64 MB working sets.

## Primary sources

- RDNA 3.5 ISA, local `~/rdna35-isa-markdown/rdna35_instruction_set_architecture.md`. Original at https://docs.amd.com/v/u/en-US/rdna35_instruction_set_architecture
- AMD GPU specifications: https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
- AMD ROCm Optimization Guide, Understanding GPU performance: https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/conceptual/introduction/understand.html
- ROCm Compute Profiler RDNA3/gfx1151: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/7.13.0-preview/conceptual/rdna/rdna-performance-model.html
- ROCprofiler-SDK thread trace/ATT: https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.2.0/how-to/using-thread-trace.html
- AMD RDNA3.5 system optimization (GPUVM/GTT): https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html
- AMD Matrix Instruction Calculator: https://github.com/RadeonOpenCompute/amd_matrix_instruction_calculator
- GPUOpen WMMA on RDNA3: https://gpuopen.com/learn/wmma_on_rdna3/
- Radeon GPU Profiler: https://gpuopen.com/rgp/ and https://gpuopen.com/manuals/rgp_manual/events_windows/
- UMR wave status: https://umr.readthedocs.io/en/main/wave_status.html
- AMD patents: US20240168719A1/US12299413B2 (dual VALU), EP3803583B1 (multi-kernel wavefront scheduler), US11074075B2 (wait instruction), US11507522B2 (memory request priority)
- LLVM AMDGPU scheduling model: https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/SISchedule.td
- Mesa ACO scheduler: https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/compiler/aco_scheduler.cpp
- Mesa SQTT: https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/common/ac_sqtt.c
- Mesa ACO ISA and hazard reference: https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/compiler/README-ISA.md
- LLVM AMDGPU hazard recognizers and features (local `~/amd-llvm-project/llvm/lib/Target/AMDGPU/`): `GCNHazardRecognizer.cpp`, `AMDGPUInsertDelayAlu.cpp`, `AMDGPUWaitSGPRHazards.cpp`, `SIInsertHardClauses.cpp`, `GCNFeatures.td`, `AMDGPUCoExecInfo.h`. Notes with line references in `~/tmp/mgpusim/llvm-gfx11-hazard-notes.md`
- ROCm Compute Profiler RDNA3 WGP and roofline rates: https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/rdna/wgp.html
- Coelacanth's Dream, RDNA 3 CU block diagram details (1xSIMD64 and 2xSIMD32 modes, WMMA as dot micro-ops, SIMD8 transcendental, cache line sizes): https://www.coelacanth-dream.com/posts/2022/11/16/amd-rdna_3-some-details/
- Chips and Cheese, RDNA 4's out-of-order memory accesses (the RDNA 3 in-order cross-wave return path and the wave X / wave Y experiment): https://chipsandcheese.com/p/rdna-4s-out-of-order-memory-accesses
- Chips and Cheese, Latency Testing is Hard (Infinity Fabric clock scaling with outstanding requests): https://chipsandcheese.com/p/latency-testing-is-hard-rdna-3-power-saving
- Rocjitsu memory wait coverage (RDNA3.5 counter classes, capacities, and in-order retirement): https://rocm.github.io/rocm-systems/rocjitsu/memory-wait-counter-coverage/
- wavewait (RDNA3 SQTT decoder, cause rules, and 14 hand-written gfx1100 probes): https://github.com/amarbarosys/wavewait
- Open SQTT decoders usable to produce hardware issue timelines: https://github.com/FireBurn/OpenRGP, https://github.com/hlky/rgp-inspect, `svod_device::sqtt` (Rust port of AMD's rocprof-trace-decoder for gfx11/gfx12), tinygrad `renderer/amd/sqtt.py`
- AMDResearch/intellikit (`metrix` gfx1151 backend validated on Strix Halo, `counter_defs.yaml`, `linex` source-level SQTT): https://github.com/AMDResearch/intellikit
- GPU Benchmarks issue #203 (one-variable-at-a-time loop variants) and PR #204: https://github.com/sarchlab/gpu_benchmarks/issues/203
- IREE discussion #23584 (ATT per-instruction stall analysis of an RDNA3 matmul, LLM-assisted): https://github.com/iree-org/iree/discussions/23584
- NaviSim: https://sarchlab.org/navisim_pact_2022.pdf
- MGPUSim: https://sarchlab.org/mgpusim-isca2019.pdf
- Chips and Cheese Strix Halo memory subsystem: https://chipsandcheese.com/p/strix-halos-memory-subsystem-tackling
- Chips and Cheese Infinity Cache evaluation: https://chipsandcheese.com/p/evaluating-the-infinity-cache-in
- Chips and Cheese Strix Halo overview: https://chipsandcheese.com/p/amds-chiplet-apu-an-overview-of-strix
- shisa-ai gfx1151 roofline: https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/ROOFLINE-gfx1151.md
- Strix Halo HomeLab power modes: https://strixhalo.wiki/Guides/Power_Modes_and_Performance/
- Upstream MGPUSim calibration: `gpu_perf_scripts/calibration/`, `docs/mi300x-v1.1-benchmark-parity.md`, PRs #276, #369, #379, #380, #381, #382, #385, #386
- Local research notes: `~/tmp/mgpusim/gfx1151-timing-first-principles.md` (beyond-ISA mechanisms, upstream methodology, proposed probe order) and `~/tmp/mgpusim/gfx1151-timing-model-research.md` (ISA constraints, patents, counter semantics). `~/tmp/mgpusim/pmc-list.txt` is the development machine's gfx1151 PMC list
- FeatherAttn bf16 D128 forward assembly-generator plan: `~/feather-attn/docs/feather_attn_gfx1151_fwd_tensile_plan.md` (attention-shaped LDS fragment, VMEM port/tracker, WMMA/VALU co-issue, barrier/de-phasing, and probe table)
