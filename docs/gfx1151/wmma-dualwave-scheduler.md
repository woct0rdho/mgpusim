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

The aggregate WMMA cost is about 32.8-33.6 cycles per WMMA per SIMD across one to eight waves per SIMD. This is close to the nominal 32-cycle occupancy. The attention-shaped data's 29-cycle and 113-cycle numbers are per-wave latency at one and four waves, not aggregate throughput. A fixed 32-cycle model is therefore a reasonable first-order aggregate prior for this kernel, but it is not a latency model and does not by itself explain the change in per-wave latency.

### Model versus hardware

The simulator used the same kernel with `repeat-groups=1024`. The hardware cycles are clock-normalized from the table above. The simulator's `kernel_time` is at the virtual 1 GHz clock.

| `wg-x` | Waves/SIMD | Hardware cycles/group | Model cycles/group | Model gap |
|---:|---:|---:|---:|---:|
| 128 | 1 | 268.8 | 292.3 | +8.7% |
| 256 | 2 | 533.3 | 516.4 | -3.2% |
| 512 | 4 | 1054.7 | 1028.5 | -2.5% |
| 1024 | 8 | 2099.5 | 2052.8 | -2.2% |
| 20 x `wg=256` | 2 | 539.9 | 528.8 | -2.1% |

The earlier model was 54% and 114% too slow at four and eight waves. The dominant error was not the 32-cycle WMMA occupancy or the 64-byte fetch line. It was the CU's single shared vector decoder queue: a four-entry FIFO fed all four SIMDs. Four WMMAs of one SIMD could fill the queue, so other SIMDs' prologue VOPDs waited for many WMMA slots. The per-CU metrics showed this directly: `WavefrontState.issue_wait_vopd` grew to 51,551 wave-cycles at four waves and 742,957 at eight, while the hardware is governed by per-SIMD issue.

The model now limits the vector decoder to one queued instruction per SIMD and the issue arbiter serves the wavefront that has waited longest since its last issue, rather than always the oldest wavefront in a pool. With those two changes, the register-only WMMA probe is within about 3% at two to eight waves per SIMD and grid 20. The remaining +8.7% at one wave per SIMD is a prologue/startup and fixed-instruction effect, not a WMMA occupancy error. This is still an aggregate calibration: it does not yet model WMMA/VALU co-issue.

### VALU and VOPD interleave

A `wmma_valu_scheduler_kernel` variant is now part of the same HSACO and the hardware benchmark selects it with `--valu`. The simulator selects it with `-kernel wmma_valu_scheduler_kernel`. The current measurements use that formal variant. The compiler emits four `v_dual_add_f32` VOPD instructions for its eight adds. A VOPD-off and dependent-consumer variant is still needed to separate issue cost from execution cost.

| Case | Baseline ms | Interleaved ms | Increase | Cycles/group | Cycles/add |
|---|---:|---:|---:|---:|---:|
| 1 wave/SIMD (`wg-x=128`) | 11.7865 | 11.9748 | 1.60% | 4.31 | 0.54 |
| 4 waves/SIMD (`wg-x=512`) | 46.1588 | 47.1740 | 2.20% | 23.2 | 2.91 |

The marginal cost is roughly 4.3 cycles per group at one wave and 23.2 cycles per group at four waves for eight adds, or about 0.54 and 2.91 cycles per add. The current model now gives a VOPD a two-cycle issue occupancy instead of treating it as two full VALU instructions. After the per-SIMD queue fix it still adds about 13 cycles/group at one wave and 32 cycles/group at four waves for this variant, versus 4.3 and 23.2 on hardware. It has no VALU co-issue with WMMA and does not split a VOPD into two operations, so it remains too expensive. This is a remaining spurious part of the model, not a constant that can be fixed by changing 32 to another number. A VOPD-off and dependent-consumer probe is still needed before fitting the remaining gap.

### Current model audit

| Mechanism | Current model | Evidence status |
|---|---|---|
| WMMA occupancy | Fixed 32 cycles per instruction | Aggregate is close (32.8-33.6) for this kernel. Per-wave latency and co-issue are not modeled. Keep as a prior, not a calibrated latency. |
| SIMD execution | One non-pipelined execution slot, scoreboard disabled | Cannot overlap WMMA with independent VALU or with another wave's WMMA. This is now the main remaining execution-side gap. |
| Vector decoder | One four-entry FIFO per CU, shared by four SIMDs | Was the dominant high-wave error: one SIMD's WMMAs filled the queue and starved other SIMDs' prologue VOPDs. Now limited to one queued instruction per SIMD. The aggregate WMMA fit improved from +54%/+114% to -2.5%/-2.2% at four/eight waves. |
| VALU co-issue | None while WMMA occupies the SIMD | Contradicted by the interleave measurement and attention evidence. |
| VOPD | Functional execution only. Timing gives it a provisional two-cycle issue occupancy and does not split two operations | Not fully calibrated. The compiler already emits VOPD in the setup and in the added-VALU variant. It remains too expensive because there is no co-issue. |
| Issue rotation / `isFastVALU` | Detailed classification exists, but rotation is off for gfx1151 | Inert and overcomplicated for this probe. Do not calibrate from WMMA results. |
| Scoreboard WMMA latency | `scoreboardLatency` returns 4 cycles for any VALU and has no WMMA rule | Latent bug. If the scoreboard is enabled before this is fixed, WMMA results are released 28 cycles too early. |
| `s_delay_alu` | VALU dependencies resolve five cycles after issue | A conservative rule, not a gfx1151 calibration. The compiler emits it around the WMMA loop. The current 32-cycle SIMD occupancy hides it. |
| `s_waitcnt_depctr` | Three-cycle drain | Unverified. Not exercised by this kernel. |
| Branch / scalar | Three-cycle branch pipeline. Scalar unit scaffolding | Not independently calibrated. The loop's taken branch is important for fetch. |
| Instruction fetch | 64-byte fetch lines, one demand fetch at a time, no prefetch or block fetch. Taken branch clears the wave's instruction buffer | Still a structural mismatch: hardware/LLVM evidence says 128-byte instruction lines. It was not the dominant error in this register-only WMMA probe after the decoder fix, but it must be measured with a dedicated fetch probe. |
| Clauses / priority | Clause locking and user priority are modeled | The WMMA loop does not use clauses. Untested by this probe. |
| WGP-wide WMMA contention | No cross-WGP mechanism | The grid-20 result matches grid-1, so this probe gives no evidence for one. |

The fixed 32-cycle value is not obviously spurious for aggregate throughput of this specific chain. The clearly spurious or unsupported parts now are the non-pipelined WMMA/VALU interaction, the VOPD treatment, the WMMA scoreboard latency, and the still-unmodeled front-end details. The shared decoder queue was a real model bug and is fixed.

## Measurement Protocol

For every hardware timing case:
- Use the fixed-clock wrapper from `docs/gfx1151/benchmark-clock.md`, target 1500 MHz.
- Warm up for several seconds and record the actual SCLK. The APU ramps over about four seconds.
- Prefer a long steady-state repeat and report cycles after normalizing by the measured clock. Do not compare raw milliseconds across runs with different clocks.
- Run enough independent samples to report median and a 95% confidence interval. Instruction counts should be exact. Cycle counters should be compared with their measured spread.
- Keep the hardware output check enabled.

The hardware harness now reports warm and timed SCLK, average, min, median, p90, and max over per-launch events. It still needs rocprof/RGP/ATT collection before counter comparisons can be trusted.

Collect at least 20-30 repeated samples per case after warmup. Report the median and a 95% confidence interval, not only the mean. Instruction counts should match exactly. Cycle counters need the observed interval plus the counter quantum. Keep model tolerance separate from measurement uncertainty: a model passes only when its estimate lies inside the hardware interval expanded by a predeclared model budget, and when the wave-count trend and intermediate counters agree.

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

## Planned Model Changes

- Fixed probe verification wiring. Both hardware and simulator checks now run.
- Fixed reporter initialization. `WavefrontState`, `FrontendState`, `SchedulerPopulation`, and CPI metrics can be collected with `-report-all`.
- Added a per-SIMD vector-decoder queue limit and oldest-waiting issue arbitration. This removed the high-wave scheduler error.
- Keep the fixed 32-cycle WMMA prior as an aggregate fit. It is not yet a per-wave latency or co-issue model.
- Implement VALU/WMMA co-issue and VOPD pairing from `wmma_valu`. Do not use the gfx942 `IssueRotation` or fast-VALU rules as gfx1151 evidence.
- Fix WMMA scoreboard timing before enabling the register scoreboard. A WMMA result cannot become available after four cycles.
- Replace the 64-byte fetch model and taken-branch buffer behavior with architecture-appropriate 128-byte line fetch, then calibrate block fetch/prefetch and branch redirect with `wmma_fetch`.
- Keep `s_delay_alu`, `s_waitcnt_depctr`, clause, and priority behavior out of the WMMA calibration until their own probes exist. They are currently hidden or untested.
- Validate against instruction counts, wave-state distributions, `SQ_WAIT_INST_VALU`, `SQ_WAIT_IFETCH`, `SQ_INSTS_*`, and ATT issue intervals, not only elapsed time.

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

The VALU variant uses the same binary with `--valu`. For the timing model select it with `-kernel wmma_valu_scheduler_kernel`.

The warmup must cover the SCLK ramp. The reported clock should be stable near 1500 MHz before the timed samples. For short launches such as `wg-x=128`, use enough warmup launches to hold the clock. 50 launches was not enough on this APU. `--warmup 400` for `wg-x=128` and `--warmup 200` for `wg-x=256` were sufficient. The high-wave cases needed about 50-100.

## Next Steps

- Extend the current dependent chain with independent-accumulator and VALU-ratio variants. The current kernel already covers the occupancy and aggregate cases.
- Add a VOPD-off and dependent-consumer VALU variant, then model VALU co-issue/VOPD pairing.
- Add a WMMA-free fetch/branch probe and calibrate the 64-byte versus 128-byte behavior before applying the model to larger kernels.
- Replace the fixed WMMA latency only after the chain and occupancy probes separate latency from aggregate throughput.
- Use the calibrated WMMA aggregate path as an input to the FP16 matrix multiplication milestone.
