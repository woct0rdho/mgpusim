# WMMA Dual-Wave Scheduler Microkernel Plan

## Purpose

This microkernel isolates wave32 WMMA execution without VMEM or LDS traffic. It is the smallest calibration target for:
- `v_wmma_f32_16x16x16_f16` functional semantics
- WMMA instruction latency and throughput
- issue behavior with one or more resident waves
- SIMD and WGP scheduler competition
- front-end pressure from a repeated WMMA instruction stream

The current kernel executes eight dependent WMMA instructions per repeat group and writes one accumulator value per lane.

## Current Findings

### Functional status

The hardware and simulator harnesses now verify every output lane. The WMMA probe calls `EnableVerification()` itself. The sample `-verify` flag only updates the wrapper experiment. The sibling load/WMMA probe received the same fix. A small emulation and timing launch both passed the output check.

The timing model now runs the kernel and the reporting path works. `-report-wavefront-state`, `-report-frontend-state`, and `-report-all` now collect `WavefrontState`, `FrontendState`, `SchedulerPopulation`, and CPI metrics. The reporter injects CU trackers from an after-initialization hook, so it no longer asks for a CU middleware before the CU exists.

### Hardware baseline at a fixed clock

The APU does not jump to the requested SCLK immediately. The measurements below used `fixed 1500 MHz`, enough per-case warmup to reach steady state, and a recorded SCLK of 1494-1500 MHz. The benchmark used `repeat-groups=65536`, one workgroup, and reports the median of 20 timed launches. The harness now prints warm and timed SCLK and per-launch min/median/p90/max.

| `wg-x` | Waves/WG | Waves/SIMD | Median ms | Measured SCLK | Cycles/group | Cycles/WMMA/SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4 | 1 | 11.7908 | 1494 | 268.8 | 33.60 |
| 256 | 8 | 2 | 23.3012 | 1500 | 533.3 | 33.33 |
| 512 | 16 | 4 | 46.0948 | 1500 | 1054.7 | 32.96 |
| 1024 | 32 | 8 | 91.7303 | 1500 | 2099.5 | 32.81 |

A low-workload case such as `wg-x=128` needs a longer warmup than a high-workload case to reach the fixed SCLK. With only 50 launches it was still around 1130 MHz and the raw time was not comparable. The reported clock must be part of every result.

`grid-x=20` with `wg-x=256`, 20 workgroups of eight waves, had a median of 23.5897 ms at 1500 MHz, 539.9 cycles/group, within about 1.2% of the one-workgroup case. This probe therefore shows no evidence of a WGP-wide or cross-WGP WMMA contention mechanism. The useful scaling is waves per SIMD, not total waves per WGP.

The aggregate WMMA cost is about 32.8-33.6 cycles per WMMA per SIMD across one to eight waves per SIMD. ATT later showed that this is the pipe throughput and latency, not a 32-cycle execution occupancy: a WMMA executes in one cycle but waits in a four-entry per-SIMD FIFO. The attention-shaped data's 29-cycle and 113-cycle numbers are per-wave latency at one and four waves, not aggregate throughput.

### Current committed model versus hardware

At commit `b8ea28a3` (`repeat-groups=1024`, `grid-x=1`), comparing the simulator against the fixed-clock benchmark table and the repeated hardware PMC runs (`repeat/rep1..rep5` plus `pmc/base-256-cycles` and `pmc/base-1024-cycles`) gives:

| `wg-x` | Waves/SIMD | HW steady-state cycles/group | HW `SQ_BUSY_CYCLES`/group | Model `cu_busy_cycles`/group (`SQ_BUSY` gap) | Model `kernel_time` cycles/group | HW `SQ_WAVE_CYCLES` | Model `total_wave_cycles` (`SQ_WAVE` gap) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 268.8 | 274.3-274.7 | 273.16 (-0.49%) | 277.78 | 1,123,665-1,125,096 | 1,118,844 (-0.49%) |
| 256 | 2 | 533.3 | 539.2-539.4 | 533.55 (-1.05%) | 538.12 | 4,416,998-4,418,387 | 4,370,547 (-1.06%) |
| 512 | 4 | 1054.7 | 1065.8-1066.4 | 1067.00 (+0.08%) | 1071.54 | 17,328,950-17,365,122 | 17,480,887 (+0.85%) |
| 1024 | 8 | 2099.5 | 2121.0-2121.4 | 2133.92 (+0.60%) | 2138.41 | 68,776,858-68,791,769 | 69,917,755 (+1.65%) |

Note that `SQ_BUSY_CYCLES`/group at `repeat-groups=1024` is 5-22 cycles higher than the `repeat-groups=65536` steady-state cycles/group because single-dispatch PMC totals include ~1,000-2,200 cycles of uncalibrated prologue `s_load` latency (`SQ_WAIT_CNT_LGKM` is 3,989-6,548 wave-cycles on hardware at `wg-x=128` versus ~150 in the model) and epilogue `global_store_b32` drain. Limiting `VectorDecoder` to one queued instruction per SIMD and arbitrating by oldest-waiting wave (`LastIssueCycle`) genuinely fixed a real +54%/+114% cross-SIMD prologue-VOPD starvation bug, and separating `SMEM` from `Scalar` made `SQ_INSTS_SALU` exact. However, the current WMMA/VALU timing model is not yet structurally clean: `wg-x=256` and `wg-x=1024` were omitted from `compare_pmc.py` and miss unpadded hardware ranges (`+1.13M` excess wave-cycles at `wg-x=1024` because the model's `33.33` initiation-interval floor cannot reach hardware's `32.81` cycles/WMMA), taken loop branches wipe `InstBuffer` and fabricate `8,200`-`49,000+` bogus L1I cache hits, single-wave issue takes 2-4 cycles per instruction instead of 1, and wait-reason counters are inverted in multiple variants.

### ATT and hardware counter evidence

Thread trace is available on gfx1151 through `rocprofv3 --att`. Because the target ID on gfx10+ selects a WGP, a one-workgroup launch can miss it. Launching `--grid-x 20` with `--att-target-cu 0 --att-simd-select 0` reliably captures steady-state wave32 instruction timelines (`~/tmp/mgpusim/wmma-dualwave-validation/att-matrix/` and `att_stats.txt`). On gfx10+, `time + stall` is issue time, `duration - stall` is execution occupancy, `idle` is pre-issue sequencer wait before the instruction is presented for execution-unit admission, and `stall` is post-selection execution-unit admission backpressure:
- Every `v_wmma_f32_16x16x16_f16` has `duration - stall = 1` cycle. The ~32-33 cycles per WMMA is pipeline latency and FIFO drain interval, not occupancy of the SIMD issue slot.
- In `base-128`, WMMAs 2-4 issue in consecutive single cycles (`lat = 1.00, stall = 0.00, idle = 0.00`), WMMA 5 stalls `24.90` cycles, and WMMAs 6-8 each stall `32.87` cycles (`lat = 33.87`). In `novopd-128` (`0108..0128`), five C-reuse WMMAs enter an empty pipe back-to-back in five single cycles (`1` executing in the matrix pipe plus `4` buffered in the per-SIMD FIFO).
- Adjacent WMMAs writing and reading the exact same accumulator (`v[1:8] -> v[1:8]` or `v[0:7] -> v[0:7]`) forward the accumulator internally (`C-reuse`) at 1-cycle issue spacing, even across an intervening `s_delay_alu`. Any intervening VALU instruction breaks C-reuse forwarding and forces the next WMMA on that accumulator to wait ~33 cycles (`chain-128`).
- `s_delay_alu` executes in zero cycles, produces no ATT hit record, decodes `instskip` with `SAME = 0` (next instruction), `NEXT = 1` (second instruction), `SKIP_1 = 2` (third instruction), and uses the producer class's actual completion latency (~5 cycles for ordinary VALU, matrix-pipe completion for WMMA).
- ATT timelines are identical for `wg-x = 32`, `64`, and `128` (1 wave on 1, 2, or 4 SIMDs of a WGP), confirming zero cross-SIMD or cross-WGP WMMA contention.
- Ready single-wave instructions (`s_mov_b32`, `s_add_i32`, `v_mov_b32`, `v_add_f32`, `v_dual_mov_b32`, `v_dual_add_f32`, and C-reuse `v_wmma`) all issue back-to-back at 1-cycle spacing (`lat = 1.00`) in ATT.

### VALU and VOPD interleave

`wmma_valu_scheduler_kernel` (`--valu`, 4 `v_dual_add_f32` per group), `wmma_valu_chain_scheduler_kernel` (`--valu-chain`, 8 `v_add_f32` interleaved 1-for-1 between WMMAs), and `wmma_valu_novopd_scheduler_kernel` (`--valu-novopd`, 8 unpaired `v_add_f32` in bursts of 2, 4, and 2) live in the same HSACO:

| Case | Baseline ms | Interleaved ms | Increase | Marginal cycles/group | Marginal cycles/VALU inst |
|---|---:|---:|---:|---:|---:|
| 1 wave/SIMD, independent VOPD (`wg-x=128`, 4 VOPD) | 11.7865 | 11.9748 | +1.60% | +5.4 | 1.35 |
| 1 wave/SIMD, dependent chain (`wg-x=128`, 8 VOP2) | 11.7865 | 12.1453 | +3.05% | +8.4 | 1.05 |
| 1 wave/SIMD, independent VOP2 (`wg-x=128`, 8 VOP2) | 11.7865 | 12.1530 | +3.11% | +8.4 | 1.05 |
| 4 waves/SIMD, independent VOPD (`wg-x=512`, 4 VOPD) | 46.1588 | 47.1740 | +2.20% | +23.2 | 5.80 (1.45/wave) |
| 4 waves/SIMD, dependent chain (`wg-x=512`, 8 VOP2) | 46.1588 | 48.0953 | +4.20% | +44.3 | 5.54 (1.38/wave) |
| 4 waves/SIMD, independent VOP2 (`wg-x=512`, 8 VOP2) | 46.1588 | 48.1752 | +4.37% | +46.2 | 5.77 (1.44/wave) |

Crucially, in all three existing `--valu*` kernels all 8 WMMAs still accumulate into one register tuple `v[0:7]`, so inserting VALU instructions between WMMAs simultaneously breaks C-reuse forwarding and triggers ~33-cycle `s_delay_alu` or RAW holds. That conflates accumulator-chain stalls with true VALU/WMMA pipe contention and must be separated using independent accumulators (Studies 1 and 2 below).

### Determinism and semantics of hardware validation counters

Across the 10 repeated fixed-clock hardware collections per case in `~/tmp/mgpusim/wmma-dualwave-validation/pmc/`:
- Exact deterministic counters (`min == max` across all runs): `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32` (not yet collected in the saved CSVs, must be added), `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, `SQ_WAVES`, `SQC_ICACHE_HITS` (`12-23` total per kernel, zero steady-state loop hits), and `SQC_ICACHE_MISSES` (`1`).
- Pre-issue vs. post-selection wave-wait counters are disjoint and deterministic at 1 wave/SIMD: On RDNA 3.5, `SQ_WAVE_CYCLES = ActiveInstCycles + SQ_WAIT_ANY + SQ_WAIT_INST_ANY`. `SQ_WAIT_ANY` aggregates pre-issue sequencer holds (`ATT Idle`: `SQ_WAIT_DELAY_ALU + SQ_WAIT_IFETCH + SQ_WAIT_CNT_LGKM + ...`), while `SQ_WAIT_INST_ANY` aggregates post-selection SIMD/unit admission stalls (`ATT Stall`: `SQ_WAIT_INST_VALU + ...`, e.g. in `novopd-128`, `SQ_WAIT_ANY = 305,256` and `SQ_WAIT_INST_ANY = 769,480`, summing with `82,084` active cycles to `SQ_WAVE_CYCLES = 1,156,820`). Contrary to the earlier assumption that hardware arbitrates nondeterministically between `SQ_WAIT_DELAY_ALU` and `SQ_WAIT_INST_VALU`, both counters have zero variance (`min == max`) across all 10 runs in every `wg-x=128` case and in `valu-512` (and <=0.2% two-value dispatch-phase spread in `base-512`/`chain-512`/`novopd-512`). Dividing `SQ_WAIT_INST_VALU` by `waves * repeat_groups` (`4096` at `wg-x=128`) matches summed per-instruction ATT `stall` to `<0.5` cycles/iter across every variant: `base-128` `123.88` PMC vs. `123.51` ATT, `valu-128` `17.00` vs. `17.01`, `chain-128` `0.00` vs. `0.00`, `novopd-128` `187.85` vs. `187.38`.
- Instruction fetch wait (`SQ_WAIT_IFETCH`) vs. L0I cache hits (`SQC_ICACHE_HITS`): Even though steady-state loop iterations cause zero L0I tag hits (`SQC_ICACHE_HITS = 12-23` total across 1,024 iterations), `SQ_WAIT_IFETCH` is `21,838-22,162` wave-cycles at `wg-x=128` (`5.35-5.41` cycles/wave/iter) and `87,632-89,931` at `wg-x=512` (`5.35-5.49` cycles/wave/iter). Short backward branches stay inside the wave's buffered instruction window without accessing L0I tags, while still charging an ~5.4-cycle taken-branch redirect bubble to `SQ_WAIT_IFETCH`.
- Tight steady-state cycle counters (`SQ_BUSY_CYCLES`, `SQ_WAVE_CYCLES`): Total single-dispatch cycle counters vary by only `0.01%-0.21%` at fixed 1500 MHz, dominated by prologue `s_load` memory jitter (`SQ_WAIT_CNT_LGKM` spread of ~250-1,400 wave-cycles at `wg-x=128` and ~2,000-9,300 at `wg-x=512`). Subtracting two repeat counts (`repeat=1024` minus `repeat=256`) cancels prologue and epilogue noise and isolates the deterministic steady-state loop slope.

## RDNA 3.5 Low-Level Hardware Design for This Microkernel

Implementing a causal model that generalizes to `Feather` `mm_fp16` and `FeatherAttn` requires representing the actual RDNA 3.5 (`gfx1151`) WGP/SIMD32 pipeline stages documented in the RDNA 3.5 ISA (§1.2, §2.1, §5.7, §7.6, §7.9.1, §16), AMD LLVM (`SISchedule.td`, `GCNHazardRecognizer.cpp`, `AMDGPUInsertDelayAlu.cpp`), AMD dual-VALU/scheduler patents (US20240168719A1 / US12299413B2, EP3803583B1), and our ATT traces:
- WGP, CU, and SIMD32 organization: Each WGP contains 2 CUs / 4 independent SIMD32 engines (16 resident wave32 slots per SIMD32). Each SIMD32 owns private wave instruction buffers (IBs), its own wave-issue arbiter (1 instruction issued per cycle per SIMD32), a 1,536-VGPR/lane vector register file organized into 4 banks (`vgpr % 4`) with bank operand caches, dual 32-lane vector execution pipes (`Float/Int` + `Float` enabling single-wave wave32 VOPD), 32-pass dot2 matrix hardware (`Write8PassWMMA = 32` cycles for `v_wmma_f32_16x16x16_f16`), and a quarter-rate 8-lane transcendental unit (`SIMD8`, 4-cycle throughput for `v_exp_f32`/`f16`). Scalar ALU/SMEM and Branch units sit above individual SIMD32s at the CU/WGP front end.
- Instruction buffer (IB) and loop target retention: Waves fetch 128-byte lines from the 32 KiB L0I cache into per-wave IB slots spanning at least two fetch windows (>=256 B). All four kernels' steady-state loops are `80-116` bytes (`0x50-0x74` B), so a taken backward `s_cbranch_scc0` jumps to an address already resident in the wave's IB/line buffer (`ΔSQC_ICACHE_HITS = 0` per iteration) and only incurs an ~5-cycle PC-redirect / decode-head bubble (`SQ_WAIT_IFETCH ≈ 5.4` cycles/iter, invariant from 1 to 4 waves/SIMD).
- Two-stage wave scheduling (`SQ_WAIT_ANY` pre-issue vs. `SQ_WAIT_INST_VALU` post-issue FIFO):
  - Stage 1 - Pre-issue sequencer and per-SIMD arbiter (`ATT Idle`, `SQ_WAIT_ANY`): Each wave's IB head checks explicit pre-issue gates: IB non-empty / post-branch redirect (`SQ_WAIT_IFETCH`), `s_waitcnt` (`SQ_WAIT_CNT_VMVS`/`LGKM`), `s_waitcnt_depctr`, `s_barrier`, scalar/EXEC readiness, and active `s_delay_alu` countdown timers (`SQ_WAIT_DELAY_ALU`). As documented in ISA §5.7 (`S_DELAY_ALU`), the RDNA 3.5 arbiter selects 1 ready wave per cycle per SIMD by `{min(3, SysPrio + UserPrio), WaveAge}` without checking general VGPR scoreboard readiness. Holding a wave via `s_delay_alu` keeps it in Stage 1 (`Idle`) so co-resident waves on the same SIMD can issue unimpeded.
  - Stage 2 - Per-SIMD post-issue / operand FIFO (`ATT Stall`, `SQ_WAIT_INST_VALU`): Once the arbiter selects a wave's VALU/VOPD/WMMA instruction, it enters a ~4-entry per-SIMD post-issue FIFO ahead of VGPR bank read and execution. If that FIFO is full behind draining 32-cycle WMMAs-or if an unguarded RAW/operand hazard stalls the FIFO head-the selected wave stalls at SIMD admission (`Stall`, incrementing `SQ_WAIT_INST_VALU`). `novopd-128` proves that VALU instructions share this admission path rather than bypassing queued WMMAs: after `WMMA 4..8` fill `{1 executing + 4 FIFO}`, `WMMA 1` enters on a freed slot (`idle = 35.88`), unguarded `WMMA 2` stalls `22.91` cycles for the next slot and then blocks on its non-C-reuse `v[0:7]` dependency, and the next four completely independent `v_add_f32` (`v21..v24`) each stall `32.87` cycles (`lat = 33.87`) one-for-one as WMMAs drain (`22.91 + 4*32.87 + 32.99 = 187.38` ATT stall cycles vs. `187.85` `SQ_WAIT_INST_VALU` cycles/iter).
  - Single-wave issue rate: Because fetch and decode feed the wave's IB ahead of Stage 1, a single wave with ready instructions issues SALU, VOP1/2/3, VOPD, or C-reuse WMMA on every consecutive cycle (`1 inst/cycle`), not once every 2-4 cycles.
- WMMA accumulator forwarding vs. independent accumulators vs. D-to-A/B hazards (ISA §7.9.1, LLVM `GCNHazardRecognizer.cpp`):
  - Same-accumulator C-reuse (`WMMA(D, A, B, D)` immediately followed by `WMMA(D, A', B', D)`): Internal accumulator forwarding inside the matrix pipeline allows back-to-back 1-cycle issue into the 4-entry FIFO without waiting for VGPR writeback (`IsWMMACReuse`). Zero-cycle `s_delay_alu` markers between the two WMMAs do not break C-reuse (`base-128` `0094 -> 0098..00a8`, `novopd-128` `0104 -> 0108..0128`), whereas any intervening VALU instruction breaks C-reuse and requires waiting for the ~32-33 cycle matrix completion.
  - Disjoint accumulators (`WMMA(acc0)` then `WMMA(acc1)`): Production tiles (`Feather` `mm_fp16`, `FeatherAttn`) maintain 2-8 independent accumulator register ranges (`v[0:7]`, `v[8:15]`, `v[16:23]`, `v[24:31]`). Disjoint accumulators have no RAW hazard, so interleaving VALU/VOPD or LDS instructions between `WMMA(acc0)` and `WMMA(acc1)` does not trigger a 33-cycle accumulator wait-only FIFO capacity and execution-pipe / operand-port contention apply.
  - D-to-A/B RAW hazard (`WMMA` result read as matrix `A` or `B` of a later `WMMA`, as in FlashAttention $P = QK^T$ feeding $O = PV$): No internal forwarding exists from `D` into `A`/`B`. Full matrix writeback (~32-33 cycles) is required.
- Why aggregate WMMA initiation interval drops from `33.60` (1 wave/SIMD) to `32.81` (8 waves/SIMD): A wave32 FP16/BF16 `16x16x16` WMMA performs 32 dot2 passes on the SIMD32 dot hardware (`Write8PassWMMA = 32` cycles). At 1 wave/SIMD (`wg-x=128`), a single wave's 8-WMMA loop drains/partially drains the FIFO across loop-branch redirect and `s_delay_alu` boundaries (`268.8 / 8 = 33.60` cycles/WMMA). As occupancy increases to 2, 4, and 8 waves/SIMD (`33.33`, `32.96`, `32.81` cycles/WMMA), co-resident waves keep the 4-entry SIMD FIFO continuously populated across any single wave's branch redirect or `s_delay_alu` hold, asymptotically approaching the 32-cycle hardware dot-pipe service time without any wave-count-dependent hardware mode switch.
- Two candidate VALU + WMMA execution topologies (to resolve in Study 2):
  - Topology A - Shared serialized execution pipe: Downstream of the 4-entry SIMD FIFO, WMMA (32 cycles) and ordinary VALU/VOPD (1 cycle) serialize on the same SIMD32 datapath. When WMMAs keep the FIFO non-empty at high occupancy, every issued VALU or VOPD instruction extends SIMD execution time by 1 integer cycle (plus any operand/handover bubble).
  - Topology B - Parallel 32-pass dot sub-pipe + 1-cycle VALU/VOPD sub-pipe behind shared 1-inst/cycle issue port and shared 4-entry input FIFO: The SIMD32's 32-pass dot accumulator pipeline runs concurrently with the 1-cycle Float/Int + Float VALU lanes, while sharing the 1-instruction/cycle SIMD issue slot, 4-bank VGPR read ports, and the 4-entry post-issue input FIFO. Under Topology B, when independent accumulators prevent WMMAs from choking the 4-entry FIFO, up to ~16-28 VALU/VOPD issue cycles can execute in parallel inside a 32-cycle WMMA shadow (matching `FeatherAttn`'s observation that 32 `v_add_f32` / 16 VOPDs alongside 1 WMMA cost only `+6.7` cycles instead of `+16` to `+32` cycles), whereas pushing 5 WMMAs into the FIFO first still blocks subsequent `v_add_f32`s in the shared input FIFO (`novopd-128`).

## Audit of Current Implementation: Solid Parts vs. Spurious or Buggy Parts

| Component / file | Current implementation | Verdict & action |
|---|---|---|
| Per-SIMD WMMA resource (`simdunit.go`) | Each of the 4 SIMDs per WGP owns an independent WMMA FIFO/pipe | Solid (keep) - matches `grid=20` vs `grid=1` and identical `wg=32/64/128` ATT traces. |
| Vector decoder queue & arbiter (`cubuilder.go`, `issuearbiter.go`) | `simdQueueLimit = 1` per SIMD, oldest-waiting wave order (`LastIssueCycle`), `IssueRotation = false` | Solid (keep) - eliminated artificial cross-SIMD VOPD starvation. Matches round-robin age fairness at equal priority. |
| SMEM vs. SALU counter split (`insttracer.go`) & 128 B lines (`gfx1151/builder.go`) | `SMEM` counted separately from `Scalar`. `Log2CachelineSize = 7`, `InstFetchByteSize = 128` | Solid (keep) - `SQ_INSTS_SALU` matches hardware exactly. 128 B matches gfx1151 L0I line size. |
| `s_delay_alu` decode & producer latency (`scheduler_timing.go`) | Zero-cycle execution, `offset = min(instskip, 5)`. A rule stores its dependency code and resolves it against the wave's VALU/scalar history when the target instruction reaches the head, not when the marker executes. | Fixed (keep) - this counts VALU instructions between the marker and the target, which was the remaining chain/novopd attribution bug. |
| `LastIssuedWasWMMA` reset on `s_delay_alu` (`scheduler_timing.go`) | Zero-cycle specials (`s_delay_alu`, `s_nop`, `s_clause`, `s_setprio`, `buffer_gl0_inv`) preserve the C-reuse edge. A real VALU/SALU instruction clears it | Fixed - matches hardware C-reuse across `s_delay_alu`. |
| WMMA pipe intervals (`simdunit.go`, `valu_timing.go`) | Four-entry FIFO, 33-cycle interval plus one cycle every third WMMA (33.33 average), 35-cycle result latency. The wave-count switch and `WMMAWaves` are removed | Implemented (keep) - the 33.33 phase is the integer representation of the measured multi-wave average. `WMMAWaves` and the single-wave/multi-wave latency switch are gone. |
| Shared-pipe VALU charge (`simdunit.go`) | Each non-WMMA VALU advances the next WMMA admission by one cycle. The charge is causal: it moves `WMMAPipeReady`, not already-issued completions. `WMMAPipeDebt` is removed | Implemented (keep) - reproduces the measured VALU marginal cost without retroactively mutating in-flight WMMAs. |
| Single-wave issue (`decodeunit.go`, `simdunit.go`, `cubuilder.go`) | RDNA3.5 decoders pass through in the issue cycle. Every VALU/VOPD occupies one SIMD issue cycle | Fixed - ATT shows 1-cycle issue for ready SALU, VOP2, VOPD, and C-reuse WMMA bursts. The MI300X `isFastVALU` two-cycle penalty is off the RDNA3.5 path. |
| Taken-branch buffer / fetch accounting (`branchunit.go`, `scheduler.go`) | Demand fetch calls `RecordFetchRequest()`. A taken branch keeps its buffer only when the target is still inside it and block fetch is enabled | Partial - the line-fetch probe still pays a line fetch on every loop backedge, so `fetch_wait` is 10 cycles/group versus 5.4 in hardware. The block-fetch path retains the target. |
| Wait-reason attribution (`wavefrontstatetracker.go`) | The `waveInDelayALURegion` heuristic is removed. A full WMMA pipe is charged to `issue_wait_wmma` before an active delay rule, matching hardware's dominant counter at high occupancy | Fixed - the model has the right dominant delay/issue counter in all 16 cells. The sum of the two waits is within 6.8% of the hardware sum. |
| Steady-state gate (`compare_pmc.py`) | Delta between repeat 1024 and 256 across `wg=128,256,512,1024` for all four variants, exact deterministic deltas, 2.5% cycle-slope gate, dominant wait and wait-sum gate | Implemented - `compare_pmc.py` passes all gated cells. Fetch wait remains diagnostic. |


## Practical Exit Gate ("Good Enough to Move to Next Microkernel")

Upstream `gfx942` calibration gates microbenchmarks at `<= 5%` steady-state slope error with CPI-stack sanity checks (`docs/mi300x-v1.1-benchmark-parity.md`). Because our goal for `gfx1151` is guiding kernel-level scheduling decisions in `Feather` `mm_fp16` and `FeatherAttn`-such as choosing accumulator tile count, sizing the VALU/VOPD softmax or epilogue shadow per WMMA, and trading VGPR pressure against wave occupancy-we do not need exact prologue/epilogue cycle parity here, nor do we need cold icache, clause, priority, or bank-conflict models yet, but we do require tight steady-state slopes and accurate marginal derivatives from a single integer-cycle causal model.

The existing 16-cell occupancy/variant matrix now passes the practical steady-state gate. The slope is $\Delta M = M(R_2 = 1024) - M(R_1 = 256)$ over $\Delta R = 768$ repeat groups:
- Deterministic counts: exact $\Delta$ equality on `SQ_INSTS_ALL`, `SQ_INSTS_VALU`, `SQ_INSTS_WAVE32_VALU`, `SQ_INSTS_DUAL_VALU_WAVE32`, `SQ_INSTS_SALU`, `SQ_INSTS_BRANCH`, and `SQ_WAVES` for `base`/`valu`/`chain`/`novopd` at `wg-x = 128, 256, 512, 1024`.
- Cycle slopes: $\Delta\text{SQ\_BUSY\_CYCLES}/\Delta R$ and $\Delta\text{SQ\_WAVE\_CYCLES}/\Delta R$ are within `1.83%` of the fixed-clock hardware medians on all 16 cells. The gate is `2.5%`.
- Wait attribution: the model has the same dominant counter (`SQ_WAIT_DELAY_ALU` vs `SQ_WAIT_INST_VALU`) in all 16 cells. The sum of the two model waits is within `6.8%` of the hardware sum. The individual split is still approximate because the hardware counters overlap one physical stall.
- Fetch: still diagnostic. `base` is within one cycle of hardware, but `valu`/`chain`/`novopd` pay about `10` `fetch_wait` cycles/group against `5.4` because the line-fetch path does not retain a two-line loop body. The block-fetch path retains its target.
- Independent-accumulator Study 1 (`indep2`, `indep4`, `indep2-valu`, `indep4-valu`) passes at `wg-x=128,512`: deterministic counts are exact and busy/wave slopes are within 1.06%. The full VALU-ratio sweep (`wmma_valu_ratio`, `K=0..32`) remains the next calibration step before carrying the constants into `Feather` kernels.

Explicitly deferred to later probes (do not over-engineer here): cold 128 B L0I miss latency (~475 cycles) and cross-line prefetch (`wmma_fetch` / frontend probe). VOPD same-bank VGPR conflict stalls (`valu_bank` probe). `s_clause`, `s_setprio`, `s_sleep`/`s_wakeup`, and `s_waitcnt_depctr` (`va_sdst`/`va_vcc`/`sa_sdst`) forwarding latencies (`load-wmma-dualwave-scheduler` and hazard probes). Prologue `s_load` / kernel-launch dispatch latency (`wmma_launch` / SMEM probes).

## Remaining Studies and Executor Instructions

### General measurement rules for the executor

- Always measure $\Delta$ across two repeat counts (`256` and `1024`) at fixed 1500 MHz: Wrap every hardware run in `./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- ...` after warming the GPU (`--warmup 400` at `wg-x=128`, `--warmup 200` at `wg-x=256`, `--warmup 100` at `wg-x=512, 1024`) and verify reported SCLK is `1494-1500 MHz`. When profiling under `rocprofv3`, ensure only a single timed kernel dispatch is profiled (or add a `--profile-only` flag to `benchmark.cpp` that runs warmup outside the profiled regex or runs 1 dispatch after clock warmup. If warmup/verify rows are present in CSV, take the timed-dispatch row explicitly rather than averaging warmup + verify rows).
- Collect the three `rocprofv3` PMC groups without triggering `Error 38`, adding `SQ_INSTS_DUAL_VALU_WAVE32` to Group 1:
  ```bash
  # Group 1: deterministic instruction & wave counts
  ./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
    rocprofv3 -d OUT/instructions -f csv --kernel-include-regex 'wmma_.*scheduler' \
    --pmc SQ_INSTS_ALL SQ_INSTS_VALU SQ_INSTS_WAVE32_VALU SQ_INSTS_DUAL_VALU_WAVE32 \
          SQ_INSTS_SALU SQ_INSTS_BRANCH SQ_WAVES -- ./benchmark ...

  # Group 2: busy, wave, and post-issue stall cycles
  ./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
    rocprofv3 -d OUT/cycles -f csv --kernel-include-regex 'wmma_.*scheduler' \
    --pmc SQ_BUSY_CYCLES SQ_WAVE_CYCLES SQ_WAIT_INST_VALU SQ_WAIT_INST_ANY \
          SQ_WAIT_ANY -- ./benchmark ...

  # Group 3: pre-issue waits and L0I cache
  ./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
    rocprofv3 -d OUT/waits -f csv --kernel-include-regex 'wmma_.*scheduler' \
    --pmc SQ_WAIT_DELAY_ALU SQ_WAIT_IFETCH SQ_WAIT_CNT_LGKM \
          SQC_ICACHE_HITS SQC_ICACHE_MISSES -- ./benchmark ...
  ```
- Inspect exact compiler-emitted ISA before interpreting any counter: Disassemble the compiled HSACO (`llvm-objdump -d --mcpu=gfx1151 embed.hsaco`) and record exact loop instruction order, VOPD pairings (`::`), and `s_delay_alu` immediates (`instid0`, `instskip`, `instid1`). Never assume HIP C++ source order survived instruction scheduling unless locked down with `asm volatile`.
- Capture ATT on populated WGPs:
  ```bash
  ./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
    rocprofv3 -d OUT/att --att --att-target-cu 0 --att-simd-select 0 \
    --kernel-include-regex 'wmma_.*scheduler' -- ./benchmark \
    --repeat-groups 256 --wg-x 128 --grid-x 20 --warmup 10 --iters 1
  ```
  Use `--kernel-iteration-range` (or a warm dispatch index) so the traced dispatch is warm rather than cold-icache.

### Study 1: Independent accumulators, C-reuse boundary, and D-to-A/B hazard (`wmma_independent`)

Goal: Separate true matrix-pipe / FIFO throughput from single-accumulator C-RAW stalls, verify whether independent accumulators (`acc0..acc3`) stream at 1-cycle issue spacing across interleaved VALU ops (as in `Feather` `mm_fp16` and `FeatherAttn`), and verify the D-to-A/B RAW latency.

How to build the probe:
- Add compile-time / CLI-selectable kernel variants in `amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/kernel.hip.cpp` (and register their kernel names in `benchmark.cpp` and `main.go`), keeping loop body size `< 160` bytes so loops stay IB-resident (`ΔSQC_ICACHE_HITS = 0`) and writing the XOR/sum of all accumulators in the epilogue so dead-code elimination cannot drop any WMMA.
- Lock exact instruction order with inline assembly (do not let Clang group same-accumulator WMMAs back together). Use explicit VGPR-bound inline asm blocks (`__asm__ volatile`) for each repeat group of 8 WMMAs:
  - `indep2_base` & `indep4_base`: 8 WMMAs per group cycling across 2 (`acc0 = v[0:7]`, `acc1 = v[8:15]`) or 4 (`acc0..acc3 = v[0:7]..v[24:31]`, A/B in `v[32:39]`, total <=44 VGPRs so 8 waves/SIMD = 352 VGPRs fits well inside 1,536 VGPRs/SIMD!) accumulators in round-robin order `acc0, acc1, acc2, acc3, acc0, acc1, acc2, acc3` with no intervening VALU.
  - `indep2_valu1` & `indep4_valu1`: Same round-robin 2-accumulator and 4-accumulator 8-WMMA loop, with 1 independent `v_add_f32` (`v40`) placed immediately after every WMMA (`WMMA(acc0) -> v_add -> WMMA(acc1) -> v_add -> ...`). Compare directly against existing `chain` (`1` accumulator + `1` `v_add_f32` after every WMMA).
  - `dab_chain`: `WMMA` writing `v[0:7]`, then feeding `v[0:3]` / `v[0:7]` into src0 (`A`) of the next `WMMA` writing `v[8:15]` (tests D-to-A/B latency vs. D-to-C C-reuse).
- Check `llvm-objdump -d --mcpu=gfx1151` on the built HSACO:
  - Verify whether Clang's `AMDGPUInsertDelayAlu` inserted `s_delay_alu` in `indep2_valu1` / `indep4_valu1` and `dab_chain`. In `indep4_valu1`, an accumulator is reused only 8 VALU instructions later (`> VALU_DEP_4`), so no `s_delay_alu` will hold `WMMA(acc1)` after `WMMA(acc0) -> v_add`!
- Run fixed-clock PMCs (`repeat = 256` and `1024`, 5 reps) at `wg-x = 128, 256, 512, 1024` and ATT (`grid-x = 20`, `repeat = 256`) at `wg-x = 128` and `512`.

How to analyze & map to the model:
- Compare `indep4_base` vs. `base` at `wg-x = 128`: Does `indep4_base` run in `~8 * 32 = 256-264` cycles/group (even tighter than `base`'s `268.8` because there is no single-accumulator loop-wrap `s_delay_alu` stall) with WMMAs 1-5 issuing in 1 cycle each and WMMAs 6-8 stalling `~32` cycles each in ATT (`SQ_WAIT_INST_VALU` dominant, `SQ_WAIT_DELAY_ALU ≈ 0`)? That gives the pure unguarded WMMA FIFO capacity and integer pipe interval (expected: FIFO depth `4` + `1` executing, pipe interval `32` or `33` integer cycles).
- Compare `indep4_valu1` vs. `chain` at `wg-x = 128` and `512`: In `chain` (`1` accumulator), `v_add` broke C-reuse and caused ~33 cycles of `SQ_WAIT_DELAY_ALU` before every WMMA. In `indep4_valu1` (`4` accumulators), check whether `WMMA(acc0) -> v_add -> WMMA(acc1)` issues without a 33-cycle RAW stall (only stalling once the 4-entry FIFO fills!). Confirm scoreboard tracks WMMA busy ranges per destination VGPR (`v[0:7]` vs. `v[8:15]`), never via a per-wave scalar `WMMA_busy` flag.
- From `dab_chain` ATT `idle + stall` between producer `WMMA` and consumer `WMMA(A=D)`, read the exact integer D-to-A/B scoreboard completion latency (expected: same ~32-33 cycle matrix writeback completion as non-C-reuse VALU consumers, with C-reuse strictly gated on `dst == prev_dst && role == src2_C && no_intervening_VALU`).
- Also check the `base-128` vs. `valu-128` / `novopd-128` loop-backedge `s_delay_alu(VALU_DEP_1)` difference noted in ATT (`idle = 106.6` in `base-128` vs. `39.9` in `valu-128` and `35.9` in `novopd-128`): determine whether `s_delay_alu(VALU_DEP_k)` waits for the `k`-th prior VALU's actual dynamic FIFO completion (`base-128` where `WMMA 8` issued into a full FIFO at `t=165`, vs. `novopd-128` where `WMMA 4..8` issued into an empty FIFO at `t=0..4`? Check exact issue timestamps in raw `att-matrix` wave JSON/CSV!). Inspecting the raw per-wave timestamp sequence in `~/tmp/mgpusim/wmma-dualwave-validation/att-matrix/` for one wave over 3 consecutive iterations will resolve `s_delay_alu` producer-timestamp semantics unambiguously without even writing new code.

### Study 1 result (independent accumulators)

The independent-accumulator kernels are in the same HSACO and use `--indep2`, `--indep4`, `--indep2-valu`, and `--indep4-valu`. They cycle 8 WMMAs across 2 or 4 accumulator ranges. The `-valu` forms place one independent `v_add_f32` after each WMMA. Deterministic counts are exact (`SQ_INSTS_ALL`, VALU, VOPD, SALU, branch) and the steady-state busy/wave slopes at `wg-x=128` and `512` are within `1.06%` of hardware. This validates the scoreboard per-destination behavior and the C-reuse boundary: disjoint accumulators do not wait for a 33-cycle RAW, while the same-accumulator chain does.

### Study 2: VALU and VOPD co-issue ratio sweep (`wmma_valu_ratio`)

Goal: Distinguish Topology A (serialized 32-cycle WMMA + 1-cycle VALU execution pipe) from Topology B (parallel 32-pass dot sub-pipe + 1-cycle VALU/VOPD sub-pipe behind a shared 1-inst/cycle issue port and shared 4-entry input FIFO), and measure VOPD vs. VOP2 scaling across realistic GEMM/attention ratios.

How to build the probe:
- Using the `4`-independent-accumulator schedule (`acc0..acc3`) so C-reuse breakage never pollutes the measurement, place `K` independent FP32 operations evenly after each WMMA (`WMMA(acc_i)` followed immediately by `K` independent `v_add_f32` instructions, repeated 4 or 8 times per loop iteration).
- Sweep `K = 0, 1, 2, 4, 8, 16, 24, 32` `v_add_f32` ops per WMMA in two encoding modes:
  - VOPD mode (`K` even: `K/2` `v_dual_add_f32` instructions per WMMA): Choose bank-disjoint VGPR operands (`dstX % 4 != dstY % 4`, `src0X % 4 != src0Y % 4`, `src1X % 4 != src1Y % 4`-see ISA §7.6 VOPD bank rules) and emit explicit `v_dual_add_f32` in inline asm so VOPD pairing is 100% deterministic (`SQ_INSTS_DUAL_VALU_WAVE32` increases by `K/2` per WMMA).
  - VOP2 mode (`K` `v_add_f32_e32` instructions per WMMA): Emit explicit `v_add_f32_e32` on the same independent registers (`SQ_INSTS_DUAL_VALU_WAVE32 = 0`).
  - (Note on code size): At `K = 32` VOP2 with 4 WMMAs/iter, `4 * (8 + 32*4) = 544` bytes exceeds a 256 B IB window. For `K >= 16`, use 1 or 2 WMMAs per loop iteration (with `repeat-groups` scaled by `8x` or `4x` to keep total WMMAs constant, cycling accumulators across unrolled 2-WMMA pairs or using `acc0, acc1`) so the loop body stays `<= 160` bytes (`ΔSQC_ICACHE_HITS = 0`-verify in Group 3 PMCs!).
- Collect paired `repeat = 256` and `1024` PMCs at `wg-x = 128, 256, 512, 1024` and ATT at `wg-x = 128` and `512` (`grid-x = 20`).
- (Optional 2-point check for Phase 3 readiness): Run `K = 2, 4` with `v_exp_f32_e32` (`wmma_trans`) at `wg-x = 128, 512` to confirm whether SIMD8 quarter-rate SFU ops (`4`-cycle throughput) co-issue under the same rule with a 4-cycle SFU sub-pipe interval.

How to analyze & decide between Topology A and Topology B:
Compute steady-state cycles per WMMA on one SIMD:
$$C(K, W) = \frac{\Delta\text{SQ\_BUSY\_CYCLES}(K, W)}{\text{WMMAs\_per\_SIMD\_between\_256\_and\_1024}}$$
and plot $C(K, W) - C(0, W)$ against `N_valu_insts_per_WMMA` (`K/2` for VOPD, `K` for VOP2):
- Signature of Topology A (serialized execution pipe): At `W = 4` waves/SIMD (`wg-x = 512`), where WMMAs already saturate the pipe at `K = 0` (`C(0, 4) ≈ 32.8-33.0`), every VALU instruction steals pipe execution cycles linearly right from `N_valu = 1`: $C(K, 4) - C(0, 4) \approx +1.0 \cdot N_{\text{valu}}$ (`+0.5` cycles/add for VOPD, `+1.0` cycles/add for VOP2), with no flat plateau at small `N_valu`.
- Signature of Topology B (parallel 32-cycle dot sub-pipe + 1-cycle VALU sub-pipe, shared 1-inst/cycle issue + shared 4-entry FIFO): Because each WMMA only occupies 1 SIMD issue cycle (`1` of `32` cycles) while running for 32 cycles on the dot sub-pipe, both `W = 1` and `W = 4` exhibit a wide low-slope shadow plateau for small/moderate `N_valu` (`1 + N_valu <= 32`, provided WMMAs are spaced by VALUs rather than burst 5-deep to clog the 4-entry FIFO), followed by an issue-bound knee around `N_valu ≈ 28-31` instructions per WMMA where $C(K, W) \approx 1 + N_{\text{valu}}$ (`1` issue cycle per WMMA + `1` issue cycle per VOP2 or VOPD)! Any small non-zero slope inside the shadow (`e.g., ~0.1-0.2` cycles/inst from 4-bank VGPR operand read-port contention while the dot pipe reads A/B fragments over multiple cycles, or FIFO head blocking when `W = 4` waves queue WMMAs ahead of VALUs) will appear directly in ATT `stall` on `v_add_f32` vs. `v_wmma` and can be modeled causally (e.g., shared 4-entry FIFO + dot sub-pipe + VALU sub-pipe, plus an integer operand-read busy window of `M` cycles on WMMA entry if observed in ATT).

### Study 3: Full-occupancy steady-state baseline on existing variants (`wg = 128, 256, 512, 1024`)

Run the four existing kernels (`base`, `valu`, `chain`, `novopd`) at both `repeat-groups = 256` and `repeat-groups = 1024` across all four occupancies (`wg-x = 128, 256, 512, 1024`, 5 fixed-clock reps each) with Group 1-3 PMCs. Save under `~/tmp/mgpusim/wmma-dualwave-validation/pmc-slope/` so `compare_pmc.py` has ground-truth $\Delta$-slopes for all 16 `(variant, occupancy)` cells, not just `wg = 128, 512` at a single repeat count.

## Implementation Status

Implemented and covered by unit tests:
- `s_delay_alu` resolves each dependency against the wave's VALU/scalar history when the target instruction reaches the head, not when the marker executes. Zero-cycle specials preserve the WMMA C-reuse edge.
- RDNA3.5 decoders pass through in the issue cycle. Every VALU/VOPD takes one issue cycle. The MI300X `isFastVALU` two-cycle penalty is off this path.
- The per-SIMD WMMA FIFO uses a four-entry queue, a 33.33-cycle phase, and a 35-cycle non-C-reuse result latency. The `WMMAWaves` switch is removed.
- Each non-WMMA VALU advances the next WMMA admission by one causal cycle. `WMMAPipeDebt` is removed. Already-issued completions are never mutated.
- `insttracer.go` reports `cu_VOPD_inst_count`, matching `SQ_INSTS_DUAL_VALU_WAVE32` exactly.
- Demand line fetch records `RecordFetchRequest()`. A taken block-fetch branch keeps its buffer when the target is still buffered and charges a five-cycle redirect bubble.
- The `waveInDelayALURegion` heuristic is removed. Wait attribution uses the full-pipe and active-delay conditions in stage order.
- `compare_pmc.py` now gates steady-state deltas across `wg=128,256,512,1024` and all four variants.

Still open:
- The line-fetch path does not retain a two-line loop body. `fetch_wait` is about 10 cycles/group for `valu`/`chain`/`novopd` against 5.4 on hardware. A circular two-line instruction buffer is the structural fix. The earlier linear `InstBuffer` window experiment lost the loop target and was reverted.
- The independent-accumulator (`wmma_independent`) and VALU-ratio (`wmma_valu_ratio`) probes are not part of this 16-cell gate. They are the next calibration step before carrying constants to multi-accumulator GEMM/attention kernels.
- Cold L0I miss latency, VOPD bank conflicts, clauses/priority, `s_waitcnt_depctr`, and barrier/de-phasing remain for their own probes.

Validation commands:
```bash
go test ./amd/timing/cu/... ./amd/samples/sample/...
golangci-lint run ./... --timeout=10m
python3 ~/tmp/mgpusim/wmma-dualwave-validation/compare_pmc.py
```

## Correctness and Benchmark Commands

Build and run the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 2 --wg-x 256 --grid-x 2 --warmup 1 --iters 1
```

Run the simulator functional check (the probe calls `EnableVerification()` itself):

```bash
go run ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 \
  -repeat-groups 2 -wg-x 256 -grid-x 2
```

Run fixed-clock hardware timing (`--valu`, `--valu-chain`, `--valu-novopd` select the interleaved variants. In the simulator use `-kernel wmma_valu_scheduler_kernel`, `-kernel wmma_valu_chain_scheduler_kernel`, or `-kernel wmma_valu_novopd_scheduler_kernel`):

```bash
./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
  ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 65536 --wg-x 512 --grid-x 1 --warmup 100 --iters 10
```

Use `--warmup 400` at `wg-x=128`, `--warmup 200` at `wg-x=256`, and `--warmup 100` at `wg-x=512, 1024` so the APU reaches steady 1494-1500 MHz before timed launches. Do not carry WMMA constants into LDS-fed or VMEM-staged kernels until the `load-use-delay-probe` and `load-wmma-dualwave-scheduler` gates also pass.
