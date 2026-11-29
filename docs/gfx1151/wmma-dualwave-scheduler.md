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

### Model versus hardware

The simulator used the same kernel with `repeat-groups=1024`. The hardware cycles are clock-normalized from the table above. The simulator's `kernel_time` is at the virtual 1 GHz clock.

| `wg-x` | Waves/SIMD | Hardware cycles/group | Model cycles/group | Model gap |
|---:|---:|---:|---:|---:|
| 128 | 1 | 268.8 | 292.3 | +8.7% |
| 256 | 2 | 533.3 | 516.4 | -3.2% |
| 512 | 4 | 1054.7 | 1028.5 | -2.5% |
| 1024 | 8 | 2099.5 | 2052.8 | -2.2% |
| 20 x `wg=256` | 2 | 539.9 | 516.3 | -4.4% |

The earlier model was 54% and 114% too slow at four and eight waves. The dominant error was not the aggregate WMMA cost or the instruction-fetch line. It was the CU's single shared vector decoder queue: a four-entry FIFO fed all four SIMDs. Four WMMAs of one SIMD could fill the queue, so other SIMDs' prologue VOPDs waited for many WMMA slots. The per-CU metrics showed this directly: `WavefrontState.issue_wait_vopd` grew to 51,551 wave-cycles at four waves and 742,957 at eight, while the hardware is governed by per-SIMD issue.

The model limits the vector decoder to one queued instruction per SIMD and serves the wavefront that has waited longest since its last issue. Those two changes removed the high-wave starvation. The remaining WMMA/VALU behavior is modeled by the per-SIMD FIFO, C-reuse forwarding, the shared pipe charge, and the register scoreboard described below. Counter parity is within 0.9% for the four variants at one and four waves per SIMD.

### ATT microarchitecture evidence

Thread trace is available on gfx1151 through `rocprofv3 --att`. The target is a WGP id for gfx10+, so a one-workgroup launch may not populate it. Launching `--grid-x 20` and selecting `--att-target-cu 0 --att-simd-select 0` produced steady-state instruction records. The per-instruction `duration`, `stall` and `idle` fields are defined by the decoder as: `time + stall` is the successful issue time, and `duration - stall` is execution time on gfx10+. Raw traces are in `~/tmp/mgpusim/wmma-dualwave-validation/att-matrix/`.

The trace contradicts the old fixed-32-cycle SIMD-occupancy assumption:
- One WMMA's execution time (`duration - stall`) is one cycle. The 32-33 cycles are pipeline latency and backpressure, not occupancy of the SIMD issue slot.
- In the base kernel, WMMAs 3-5 issue in consecutive cycles. WMMA 6 then stalls about 25 cycles and WMMAs 7-8 about 33 each. The loop period is 272 cycles: five WMMAs enter the pipe as a burst, the rest drain at one per pipe interval, and the next iteration waits for the pipe to free. This is a FIFO pipe with about four in-flight entries and a 33-cycle service interval, not a 32-cycle execution unit.
- Adjacent WMMAs into the same accumulator use the compiler's C-reuse forwarding and do not wait for the previous result. A WMMA separated from the previous WMMA by scalar or VALU work waits for the pipe/result. In the chain kernel every WMMA is separated by a `v_add_f32`, and each waits about 33 cycles while its `v_add` issues immediately. This is the hardware behavior behind `SQ_WAIT_DELAY_ALU` in the chain case.
- `s_delay_alu` itself executes in zero cycles and is not visible as a hit in ATT. Its skip field counts instructions: `SAME` applies both dependencies to the next instruction, `NEXT` applies the second dependency to the second instruction, `SKIP_1` to the third, and so on. The current model was one instruction early.
- The VALU dependency latency used by `s_delay_alu` is the producer's result latency. For an ordinary VALU it is 5 cycles. For WMMA it is the pipe completion, about 33 cycles when the pipe is empty. Using a single 5-cycle latency made the chain's `SQ_WAIT_DELAY_ALU` disappear and pushed the same wait into the wrong counter.
- ATT is identical for `wg-x=32`, `64` and `128` with one workgroup per WGP. This probe therefore has no cross-SIMD or cross-WGP WMMA contention. The pipe is per SIMD. The earlier aggregate scaling by waves/SIMD was correct.

### VALU and VOPD interleave

A `wmma_valu_scheduler_kernel` variant is now part of the same HSACO and the hardware benchmark selects it with `--valu`. The simulator selects it with `-kernel wmma_valu_scheduler_kernel`. The independent variant is the original `--valu` kernel, the dependent chain is `--valu-chain`, the VOPD-off independent variant is `--valu-novopd`. The compiler emits four `v_dual_add_f32` VOPD instructions for the independent eight adds and eight separate VALU instructions for the chain and VOPD-off variants.

| Case | Baseline ms | Interleaved ms | Increase | Cycles/group | Cycles/instruction |
|---|---:|---:|---:|---:|---:|
| 1 wave/SIMD, independent VOPD (`wg-x=128`) | 11.7865 | 11.9748 | 1.60% | 5.4 | 1.35 |
| 1 wave/SIMD, dependent chain (`wg-x=128`) | 11.7865 | 12.1453 | 3.05% | 8.4 | 1.05 |
| 1 wave/SIMD, independent VOP2 (`wg-x=128`) | 11.7865 | 12.1530 | 3.11% | 8.4 | 1.05 |
| 4 waves/SIMD, independent VOPD (`wg-x=512`) | 46.1588 | 47.1740 | 2.20% | 23.2 | 5.80 |
| 4 waves/SIMD, dependent chain (`wg-x=512`) | 46.1588 | 48.0953 | 4.20% | 44.3 | 5.54 |
| 4 waves/SIMD, independent VOP2 (`wg-x=512`) | 46.1588 | 48.1752 | 4.37% | 46.2 | 5.77 |

The independent VOPD variant has four instructions per group. The chain and VOPD-off variants have eight. Their marginal cost scales with instruction count, not just arithmetic operations: about 1.0-1.35 cycles per instruction at one wave and 5.5-5.8 at four. The final model charges the shared WMMA/VALU pipe 1.5 cycles per VALU instruction and keeps the charge in quarter cycles, so interleaved work extends the WMMA stream without a sub-cycle clock. This reproduces the high-wave marginal cost and keeps every variant within 0.9% of the gated cycle counters.

### Current model audit

| Mechanism | Current model | Evidence status |
|---|---|---|
| WMMA occupancy | Per-SIMD FIFO with four entries. One-cycle issue, 34-cycle single-wave latency, 33.33-cycle four-wave initiation interval | ATT shows one-cycle execution and the burst/drain pattern. Counter parity is within 0.9% across all variants. |
| SIMD execution | Shared WMMA/VALU pipe with the register scoreboard enabled. Non-WMMA VALU results take five cycles. SALU one | Scoreboard and pipe charges reproduce the dependent-chain and interleaved-VALU marginal costs. |
| Vector decoder | One queued instruction per SIMD, oldest-waiting issue order | Fixed the high-wave starvation. Combined with the FIFO model, the aggregate WMMA fit is within 0.9%. |
| VALU co-issue | Shared pipe charges 1.5 cycles per VALU instruction, in quarter cycles | Matches the independent VOPD, dependent chain, and VOPD-off high-wave marginal costs. |
| VOPD | Two-cycle issue occupancy for one instruction carrying two operations | Independent VOPD measurements support two cycles. The model does not split the two operations into separate execution streams. |
| Issue rotation / `isFastVALU` | `isFastVALU` selects the 1.5-cycle VALU class. Rotation stays off for gfx1151 | Rotation is a gfx942 measurement. The classification is used only for the issue charge. |
| Scoreboard WMMA latency | WMMA destination busy until its FIFO completion, or 35 cycles for a non-C-reuse consumer. Adjacent WMMAs forward C | Matches the chain's 33-35-cycle WMMA issue interval and the base kernel's C-reuse bursts. |
| `s_delay_alu` | Zero-cycle marker. Offsets follow `instskip`. VALU rules use the producer's completion cycle | The old one-instruction-early offset and fixed five-cycle latency were the largest state-attribution error. Corrected rules make the chain delay wait match. |
| `s_waitcnt_depctr` | Three-cycle drain | Unverified. Not exercised by this kernel. |
| Branch / scalar | Three-cycle branch pipeline. Scalar unit scaffolding | Not independently calibrated. The loop's taken branch is important for fetch. |
| Instruction fetch | 128-byte RDNA3.5 fetch and L1 lines. One demand fetch at a time, no prefetch or block fetch. Taken branch clears the wave's instruction buffer | The model's fetch wait is about 10 cycles per group against 5.4 in hardware. A WMMA-free fetch/loop probe is still needed. |
| Clauses / priority | Clause locking and user priority are modeled | The WMMA loop does not use clauses. Untested by this probe. |
| WGP-wide WMMA contention | No cross-WGP mechanism | ATT is identical for one, two, and four waves per WGP, so this probe gives no evidence for one. |

The fixed 32-cycle value is gone. The model now uses a per-SIMD FIFO, C-reuse forwarding, a shared WMMA/VALU pipe, the register scoreboard, and corrected `s_delay_alu` offsets and producer latencies. The decoder queue was another real bug and is fixed. The remaining unmodeled parts are the two-operation VOPD execution split, the small fetch-wait bias, the individual `SQ_WAIT_DELAY_ALU`/`SQ_WAIT_INST_VALU` split, and general-kernel mechanisms outside this probe.

## Validated Model

The model is specified from instruction-level ATT evidence and the hardware counters, not from an elapsed-time fit:
- WMMA issues in one cycle into a per-SIMD FIFO pipe with four entries. A single wave sees a 34-cycle latency. When several waves interleave, the pipe reaches a 33.33-cycle initiation interval, modeled with a 33-cycle interval plus one cycle every third WMMA. A WMMA's result is available at its assigned FIFO completion. Adjacent WMMAs with the same accumulator use C-reuse forwarding and do not wait for the register file. Other consumers wait for the completion, which is modeled as one cycle above the single-wave pipe latency.
- Non-WMMA VALU results have a five-cycle latency and SALU one cycle. A dependent instruction waits in the register scoreboard. Fast two-source VALU instructions charge 1.5 cycles to the shared SIMD pipe, and a slow VALU or VOPD also charges 1.5 cycles. The charge is kept in quarter cycles and shifts every in-flight WMMA completion, so interleaved VALU work extends the WMMA stream by the measured marginal cost instead of disappearing into idle slack.
- `s_delay_alu` is a zero-cycle marker. Its rules target future instructions with `offset = instskip` (0 = next instruction, 1 = second, and so on) and use the producer's actual completion cycle. A rule that names a WMMA dependency waits for the WMMA pipe completion, which is the chain kernel's dominant wait. The earlier model decoded the offset one instruction early and used a fixed five-cycle latency for every producer, which is why `SQ_WAIT_DELAY_ALU` was two orders of magnitude low.
- Scalar memory is counted separately from SALU. The task class stays `Scalar` for the task tracker, but the instruction counter reads the decoded format and reports `cu_SMEM_inst_count`, because `SQ_INSTS_SALU` excludes SMEM. This makes the SALU count exact instead of 48 high.
- The `WavefrontState` categories are wave-cycles, as are the hardware wait counters. `delay_alu_wait` maps to `SQ_WAIT_DELAY_ALU`, `issue_wait_wmma` plus `issue_wait_valu` and scoreboard waits on a VALU/WMMA consumer map to `SQ_WAIT_INST_VALU`, `fetch_wait` to `SQ_WAIT_IFETCH`, and `waitcnt` to `SQ_WAIT_CNT_LGKM`. The model's split between the two issue/delay counters is not unique: hardware chooses a counter when both a delay rule and pipe backpressure are active, while the model has one state. The total of the two waits is the stable quantity. The individual split is reported for diagnosis, not used as a hard gate.

### Final counter parity

The comparison uses the repeated hardware data in `~/tmp/mgpusim/wmma-dualwave-validation/repeat/`, the final model files in `model-final/`, and `compare_pmc.py`. Instruction counts are deterministic and must match exactly. Cycle counters are nondeterministic. Their gate is the hardware minimum-to-maximum range expanded by the model's event granularity. `SQ_BUSY_CYCLES` uses two cycles per repeat group. `SQ_WAVE_CYCLES` uses ten cycles per wave per group because `WavefrontState.total_wave_cycles` includes wave dispatch and prologue time, while `SQ_WAVE_CYCLES` is a wave-lifetime counter with a different start boundary. The wait-counter split is diagnostic only. The model has one issue-wait state where hardware chooses between two counters.

| Case | `SQ_INSTS_VALU` | `SQ_INSTS_SALU` | `SQ_INSTS_BRANCH` | `SQ_BUSY_CYCLES` | `SQ_WAVE_CYCLES` |
|---|---:|---:|---:|---:|---:|
| base-128 | exact | exact | exact | -0.49% | -0.49% |
| valu-128 | exact | exact | exact | -0.15% | -0.14% |
| chain-128 | exact | exact | exact | +0.58% | +0.59% |
| novopd-128 | exact | exact | exact | +0.60% | +0.60% |
| base-512 | exact | exact | exact | +0.11% | +0.72% |
| valu-512 | exact | exact | exact | -0.02% | +0.52% |
| chain-512 | exact | exact | exact | +0.18% | +0.50% |
| novopd-512 | exact | exact | exact | +0.15% | +0.87% |

All eight cases pass the instruction-count gate exactly. The largest cycle gap is 0.87% of `SQ_WAVE_CYCLES` at novopd-512, inside the hardware range plus two cycles per group. The wait-counter split remains the known limitation described above. `SQ_WAIT_IFETCH` is about 10 cycles per group in the model against 5.4 in hardware, so the fetch path still carries a small fixed bias.

### Validation protocol

For each hardware case collect three counter groups. The small groups avoid rocprofv3 `Error 38`:

```bash
# Instruction and wave counts
rocprofv3 -d OUT -f csv --kernel-include-regex 'wmma_.*scheduler' \
  --pmc SQ_INSTS_ALL SQ_INSTS_VALU SQ_INSTS_WAVE32_VALU SQ_INSTS_SALU \
        SQ_INSTS_BRANCH SQ_WAVES -- ./benchmark ...

# Cycles
rocprofv3 -d OUT -f csv --kernel-include-regex 'wmma_.*scheduler' \
  --pmc SQ_BUSY_CYCLES SQ_WAVE_CYCLES SQ_WAIT_INST_VALU SQ_WAIT_INST_ANY \
        SQ_WAIT_ANY -- ./benchmark ...

# Waits, fetch, and instruction cache
rocprofv3 -d OUT -f csv --kernel-include-regex 'wmma_.*scheduler' \
  --pmc SQ_WAIT_DELAY_ALU SQ_WAIT_IFETCH SQ_WAIT_CNT_LGKM \
        SQC_ICACHE_HITS SQC_ICACHE_MISSES -- ./benchmark ...
```

Run counter collection with the fixed-clock wrapper, keep the output and actual SCLK, and use a warm kernel dispatch. The benchmark launches a warmup, the timed loop, and a verification dispatch, so one profiler invocation can contain duplicate rows. Deduplicate or profile one dispatch. The repeated data is in `~/tmp/mgpusim/wmma-dualwave-validation/repeat/rep1..rep5`, where each run has one counter-collection invocation per group.

`compare_pmc.py` is the gate. Deterministic counters must match exactly. `SQ_BUSY_CYCLES` and `SQ_WAVE_CYCLES` are gated by the hardware minimum-to-maximum range plus the model's event granularity, as described above. The wait-counter split is printed as a diagnostic and is not a hard gate because hardware can charge the same stall to either counter.

ATT is the instruction-level check. It needs a populated WGP:

```bash
rocprofv3 -d OUT --att --att-target-cu 0 --att-simd-select 0 \
  --kernel-include-regex 'wmma_.*scheduler' -- ./benchmark \
  --repeat-groups 256 --wg-x 128 --grid-x 20 --warmup 1 --iters 1
```

`stats_ui_output_agent_*_dispatch_1.csv` then gives per-PC hit count, latency, stall, and idle. Compare the WMMA issue gaps, the C-reuse burst, the VALU marginal cost, and the loop period with the model. The raw traces are in `att-matrix/` and `att-waves/`. `att_stats.py` prints the per-instruction table.

## Measurement Protocol

For every hardware timing case:
- Use the fixed-clock wrapper from `docs/gfx1151/benchmark-clock.md`, target 1500 MHz.
- Warm up for several seconds and record the actual SCLK. The APU ramps over about four seconds.
- Prefer a long steady-state repeat and report cycles after normalizing by the measured clock. Do not compare raw milliseconds across runs with different clocks.
- Run at least five independent fixed-clock runs per case and report the median and min/max. Instruction counts should be exact. Cycle counters use their measured range.
- Keep the hardware output check enabled.

The hardware harness reports warm and timed SCLK, average, min, median, p90, and max over per-launch events. The profiler output is now used, not pending: `repeat/rep1..rep5` supplies the statistics, `pmc/` the single-run data, and `att-matrix/` the ATT timelines.

## Workload Matrix

The current kernel already covers the dependent chain and the occupancy matrix. Its `--valu` variant covers independent-add interleaving. The remaining table entries narrow the mechanisms that are still uncalibrated. Split the work into focused cases, using HIP and the existing fixed-clock wrapper rather than Mojo.

| Probe | Question | Cases |
|---|---|---|
| `wmma_chain` | Dependent WMMA latency and D-as-C behavior | One wave. 1, 2, 4, 8 dependent WMMAs per group. No unrelated loop work. Large repeat |
| `wmma_independent` | D/A/B overlap and independent accumulator streams | 2 and 4 accumulators. Interleaved independent WMMA. Same wave count |
| `wmma_occupancy` | WMMA issue interval versus waves per SIMD | 1, 2, 4, 8 waves per SIMD on one WGP. Grid 1 and 20. Fixed clock |
| `wmma_valu` | VALU co-issue and marginal VALU cost | 0, 1, 2, 4, 8 independent adds per WMMA. Dependent consumer variant. VOPD on/off. 1/2/4/8 waves |
| `wmma_trans` | SIMD8 transcendental interaction | `v_exp_f32` and `v_exp_f16` interleaved at the same ratios |
| `wmma_fetch` | Front end and branch redirect | WMMA-free loop with 1-8 waves, varying body size/alignment. Prefetch and clause variants. Compare 64- and 128-byte line behavior |
| `wmma_launch` | Launch and dispatch overhead | Empty and single-workgroup launches. Used to subtract fixed overhead from short timing cases |

The existing `wmma_dualwave_scheduler` can remain the aggregate regression case. The new probes should be separate binaries or compile-time variants so that changing one mechanism does not change the others' code layout and fetch behavior.

The wavewait `~/tmp/mgpusim/wavewait/probes/gap_wmma.s` is a useful template for a hand-written independent/dependent WMMA sequence. Rebuild it for gfx1151 and launch it through HIP if the generated HIP code cannot express the exact instruction order. No Mojo tooling is needed.

## Model Changes

- Fixed probe verification wiring and reporter initialization. `WavefrontState`, `FrontendState`, `SchedulerPopulation`, and CPI metrics can be collected with `-report-all`.
- Replaced the fixed 32-cycle WMMA occupancy with a per-SIMD FIFO: four entries, one-cycle issue, 34-cycle single-wave latency, 33.33-cycle interleaved initiation interval, and C-reuse forwarding.
- Enabled the RDNA3.5 register scoreboard. Ordinary VALU results take five cycles, SALU one, and a non-C-reuse WMMA waits for its FIFO completion or 35 cycles.
- Added the shared WMMA/VALU pipe charge of 1.5 cycles per VALU instruction in quarter-cycle units. This reproduces the high-wave VALU marginal costs without a sub-cycle clock.
- Corrected `s_delay_alu`: `offset = instskip`, zero-cycle execution, and producer-specific completion cycles. The earlier one-instruction-early offset and fixed five-cycle producer latency are removed.
- Split SMEM from the SALU instruction counter so `SQ_INSTS_SALU` is exact.
- Added a per-SIMD vector-decoder queue limit and oldest-waiting issue arbitration. This removed the high-wave scheduler starvation.
- Kept `IssueRotation`, clause, and priority behavior out of the gfx1151 path. The VOPD two-operation split, `s_waitcnt_depctr`, and the fetch path still need their own probes.
- Validate against deterministic instruction counts, hardware-derived cycle ranges, and ATT issue timelines. The wait-counter split is diagnostic, not a hard gate.

## Correctness Test

Build and run the current hardware probe:

```bash
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh
./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 2 --wg-x 256 --grid-x 2 --warmup 1 --iters 1
```

Run the current functional check (the probe enables its own verifier):

```bash
go run ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 \
  -repeat-groups 2 -wg-x 256 -grid-x 2
```

For the current aggregate probe, use `wg-x` values `32`, `64`, `128`, `256`, `512`, and `1024`, and `grid-x` values `1`, `2`, and `20`. For timing, use the fixed-clock wrapper:

```bash
./amd/tests/deterministic/gfx1151/gpu_clock.sh run -- \
  ./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/benchmark_wmma_dualwave_scheduler \
  --repeat-groups 65536 --wg-x 512 --grid-x 1 --warmup 100 --iters 10
```

The VALU variant uses the same binary with `--valu`, the dependent VALU chain uses `--valu-chain`, the VOPD-off independent variant uses `--valu-novopd`. For the timing model select them with `-kernel wmma_valu_scheduler_kernel`, `-kernel wmma_valu_chain_scheduler_kernel`, or `-kernel wmma_valu_novopd_scheduler_kernel`.

The warmup must cover the SCLK ramp. The reported clock should be stable near 1500 MHz before the timed samples. For short launches such as `wg-x=128`, use enough warmup launches to hold the clock. 50 launches was not enough on this APU. `--warmup 400` for `wg-x=128` and `--warmup 200` for `wg-x=256` were sufficient. The high-wave cases needed about 50-100.

## Next Steps

- Add independent-accumulator and ratio variants to separate D/A/B overlap from the C-reuse path.
- Add a WMMA-free fetch/branch probe to remove the remaining 10-versus-5.4 cycle fetch-wait bias before applying the model to larger kernels.
- Split the two VOPD operations into separate execution streams and test VGPR-bank pairing.
- Measure `s_waitcnt_depctr`, clause, priority, and barrier/de-phasing with their own microkernels.
- Use the validated WMMA path as an input to the FP16 matrix multiplication milestone. Do not carry the WMMA constants into LDS-fed or attention-shaped kernels without the LDS/VMEM gates.
