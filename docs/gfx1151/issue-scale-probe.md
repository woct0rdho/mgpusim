# Issue-Scale and Front-End Control Microkernel Results

## Status

Closed with measured results and documented residual proposals. The probe, simulator harness, timing model changes, unit tests, and hardware/model validation artifacts are in `amd/tests/deterministic/gfx1151/issue_scale_probe/` and `~/tmp/mgpusim/issue-scale-validation/`.

## Purpose

A logical timing CU in MGPUSim represents one gfx1151 WGP (four SIMD32 units across two physical CUs: `CU 0 = SIMD 0 + SIMD 2` and `CU 1 = SIMD 1 + SIMD 3`, wave allocation order `0, 2, 1, 3`). With register-only WMMA/VALU/VOPD (`wmma-dualwave-scheduler.md`) and single-WGP VMEM/L0V (`load-use-delay-probe.md`) closed, this probe isolates four register/front-end mechanisms without VMEM or LDS traffic:
- Two-CU/WGP SALU, Branch, SMEM scaling, `s_getreg_b32`, `s_delay_alu`, and direct `s_cmp -> s_cbranch_scc` timing.
- `s_clause`, `s_setprio`, and `s_sleep` / `s_wakeup` arbitration.
- `s_waitcnt_depctr` forwarding hazards (`va_sdst`, `va_vcc`, `sa_sdst`, `va_ssrc`, combined).
- Sequential L0I instruction prefetch distance, buffer/retention cliffs, and L0I miss refill latency.

## Location and Data

- Kernel/hardware harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/hip/issue_scale_probe.hip.cpp`, `build.sh`
- Simulator/functional harness: `amd/tests/deterministic/gfx1151/issue_scale_probe/main.go`
- Hardware PMC, timer, model artifacts, and comparator: `~/tmp/mgpusim/issue-scale-validation/` (`compare_issue_scale.py`, `compare_pmc.py`, `compare_load_use.py`)
- Unit tests: `amd/timing/cu/issue_scale_test.go`, `amd/insts/disassembler_test.go`, `amd/emu/gcn3/alusopk_test.go`

All hardware numbers below use an idle GPU at fixed 1500 MHz SCLK, sequential hardware runs, `repeat=256` vs `1024` (`64` vs `256` for 2-4 KiB and `4` vs `16` for 64 KiB where noted), and in-kernel `clock64` slopes for instruction-scope cycles (cross-checked against PMC `SQ_BUSY_CYCLES`/`SQ_WAVE_CYCLES`). Model numbers use the unified default `-gpu gfx1151` configuration.

## Study 1 - SALU, branch, getreg, delay_alu, L0S SMEM

Hardware and model cycle slopes at 1500 MHz:

| Study 1 cell | HW cycles | Model cycles | Model/HW |
|---|---:|---:|---:|
| `salu_indep` mask `0x01` | 53.0 | 53.0 | 0% |
| `salu_indep` mask `0x03` | 53.0 | 53.0 | 0% |
| `salu_indep` mask `0x05` | 53.0 | 53.0 | 0% |
| `salu_indep` mask `0x0f` | 53.0 | 53.0 | 0% |
| `salu_indep` mask `0xff` | 74.1 | 72.0 | -2.8% |
| `salu_dep` mask `0x01` | 84.0 | 84.0 | 0% |
| `salu_dep` mask `0x03` | 84.0 | 84.0 | 0% |
| `salu_dep` mask `0x05` | 84.0 | 84.0 | 0% |
| `salu_dep` mask `0x0f` | 84.0 | 84.0 | 0% |
| `salu_dep` mask `0xff` | 124.8 | 134.0 | +7.3% (proposal A) |
| `cmp_branch` fillers `0,1,2,4,8` (`0x01`) | `21,22,23,25,29` | `21,22,23,25,29` | 0% |
| `cmp_branch` `f0` masks `0x03/0x05/0x0f/0xff` | `21/21/21/21` | `21/21/21/22` | <=4.8% |
| `branch_nottaken` masks `0x01..0xff` | 45.0 | 43-44 | -4.4% (proposal A) |
| `getreg_b2b` | 48.0 | 48.0 | 0% |
| `getreg_f0/f4/f8/f16` | `25/30/34/42` | `25/29/33/41` | <=3.3% |
| `valu_only` | 37.0 | 37.0 | 0% |
| `valu_delay8` (8 `s_delay_alu` per loop) | 44.0 | 45.0 | +2.3% |
| `smem_latency` masks `0x01..0x0f` | 483.0 | 474.2 | -1.8% |
| `smem_latency` mask `0xff` | 513.0 | 491.2 | -4.3% (proposal A) |
| `smem_burst4` masks `0x01..0xff` | 158.7-169.9 | 161.7-170.6 | <=2.1% |

Key findings:
- SALU issues at one instruction/cycle per SIMD: independent `s_add_u32` throughput is `53` cycles for 32 ops plus loop control, while a fully dependent chain is `84` cycles (`2` cycles/op effective latency). RDNA 3.5 therefore needs the 1-cycle fast `ScalarUnit` path with `saluResultLatency = 2`. The legacy three-stage GCN3 pipeline overpredicted independent SALU by about `2.2x` (`117` vs `53`).
- Hardware issues branches independently on all four SIMDs (mask `0xff` branch not-taken remains `45` cycles/wave). `BranchUnits` are per-SIMD and retire in one cycle.
- Direct `s_cmp -> s_cbranch_scc` slope: `cmp_branch` with `N` independent `s_mov` fillers is exactly `21 + N` cycles. The model matches all five filler points with `SCCToBranchCycles = 12` and one-cycle scalar/branch issue. This replaces the quantized ATT estimate of `9`.
- `s_getreg_b32` back-to-back reads drain scalar issue: `getreg_b2b` is `48` cycles for four reads, modeled with a `getregDrainCycles = 8` scalar deadline between consecutive reads. Single-read `getreg_f*` does not expose an extra multi-cycle stall beyond its one-cycle SALU issue in this kernel.
- `s_delay_alu` measurement: the 16-op independent VALU loop is `37` cycles, and adding eight non-stalling `s_delay_alu instid0(NO_DEP)` instructions gives `44` cycles (`+7` cycles for `8` instructions). In this serialized stream `s_delay_alu` consumes about one instruction issue cycle even though it adds no dependency wait. The model keeps one-cycle issue occupancy and zero dependency stall (`valu_delay8` `45` vs `44`, `+2.3%`).
- L0S: a `512 x 16 B` `s_load_b128` ring fits in the 16 KiB L0S. Serial load+wait latency is `~30` cycles/load (`wait lgkmcnt` `~25` cycles/load). Burst-4 amortizes it to `~10` cycles/load. The model uses L0S bank latency `6` and one extra scalar-memory issue cycle, giving `474.2` vs `483.0` serial and within `2.1%` burst scaling.

## Study 2 - `s_clause`, `s_setprio`, `s_sleep`/`s_wakeup`

Hardware vs model cycle slopes (timer/PMC average per active wave):

| Study 2 cell | HW cycles | Model cycles | Model/HW |
|---|---:|---:|---:|
| `clause_off` masks `0x03`/`0x11` | 55.0 / 77.9 | 53.0 / 79.0 | -3.6% / +1.4% |
| `clause_l4` `0x03` / `0x11` | 61.0 / 79.0 | 61.0 / 77.0 | 0% / -2.5% |
| `clause_l8` `0x03` / `0x11` | 57.0 / 76.0 | 57.0 / 68.0 | 0% / -10.5% (proposal B) |
| `clause_l16` `0x03` / `0x11` | 56.0 / 78.0 | 55.0 / 71.0 | -1.8% / -9.0% (proposal B) |
| `clause_l32` `0x03` / `0x11` | 56.0 / 78.0 | 54.0 / 64.0 | -3.6% / -18.0% (proposal B) |
| `clause_l16_b4` `0x03` / `0x11` | 56.0 / 75.8 | 55.0 / 71.0 | -1.8% / -6.4% (proposal B) |
| `prio_valu` `0x03` / `0x11` | 55.0 / 72.3 | 53.0 / 66.8 | -3.6% / -7.6% (proposal C) |
| `prio_salu` `0x03` / `0x11` | 53.0 / 66.3 | 53.0 / 71.7 | 0% / +8.2% (proposal C) |
| `prio_valu` same-SIMD wave ratio | 1.47 | 1.50 | +1.7% |
| `prio_salu` same-SIMD wave ratio | 1.50 | 1.65 | +10.3% (proposal C) |
| `sleep_0/1/2/4/8` | `22/64/128/256/512` | `22/63/127/255/511` | <=1.5% |
| `wakeup` masks `0x11/0x03/0x05` avg | `1859/1860/1857` | `1751/1747/1746` | -6.0% (proposal A) |

Key findings:
- RDNA 3.5 `s_sleep N` wakes at `64*(N-1) + 42` cycles after issue, independent of `N = 1..8`. `s_sleep 0` costs only the loop control. The model matches all five sleep points within 1.5%, and `s_wakeup` clears `SleepUntil` for all sleeping waves in the work-group with the expected early wakeup across same-SIMD, same-CU, and opposite-CU pairs.
- `s_clause` on different-SIMD waves (`0x03`) matches within 3.6% for all lengths. Clause instruction issue cost is about one cycle each. On same-SIMD waves (`0x11`), the current non-rotating issue arbiter produces 64-93 cycle VALU bound schedules depending on clause length, whereas hardware stays near `76-78` cycles. The exact clause lock scope/issue arbitration remains a proposal (B).
- `s_setprio` gives the expected same-SIMD ratio for VALU (1.50 vs 1.47) and reproduces the no-effect result for different SIMDs (`0x03` 53 vs 55). SALU priority and absolute VALU priority cycles remain within proposal C.
- `wakeup` producer timing uses the same 32-VALU loop as Study 1. Its 6% gap is the same absolute VALU-loop/priority residual (proposal A/C), while the wakeup ratio and early wakeups are correct.

## Study 3 - `s_waitcnt_depctr` forwarding hazards

Model uses per-field producer deadlines (`va_sdst = 19`, `va_vcc = 17`, `sa_sdst = 14`, `va_ssrc = 8` cycles), a combined multi-field wait, and classifies blocked `s_waitcnt_depctr` as scoreboard wait. All cells match within one cycle except one high-filler outlier:

| Hazard | HW `f0..f8` cycles | Model `f0..f8` cycles | Result |
|---|---|---|---|
| `va_sdst` | `41,41,41,41,41` | `41,41,41,41,41` | 0 cy error |
| `va_vcc` | `39,39,39,39,39` | `39,39,39,39,39` | 0 cy error |
| `sa_sdst` | `36,36,36,36,39` | `36,36,36,36,36` | `f8` -3 cy (proposal D) |
| `va_ssrc` | `30,30,30,30,33` | `30,30,30,30,32` | <=1 cy |
| combined `f0/f4` | `44 / 44` | `43 / 43` | -1 cy |

The flat slope across independent fillers is the signature of the forwarded producer deadline: up to enough fillers, the wait hides filler issue and total latency is set by the producer-to-wait deadline, not by the filler count. `s_waitcnt_depctr` wait classification was fixed in `WavefrontStateTracker` so the wait is attributed to `scoreboard_wait` instead of `exec_special`.

## Study 4 - L0I prefetch, buffer/retention, and refill

Hardware measurements (1500 MHz. Slopes over repeat `256` vs `1024`, or `64` vs `256` for footprints `>= 2 KiB`, `4` vs `16` for `64 KiB`):
- For footprints `128 B .. 2 KiB`, `SQ_WAIT_IFETCH` is `~4.3-5.3` cycles/iteration for all four `s_set_inst_prefetch_distance` settings (`default, 1, 2, 3`) and both active masks `0x01` and `0xff`. Steady-state `SQC_ICACHE_HITS` and `SQC_ICACHE_MISSES` slopes are zero. Loops stay in the L0I.
- At `4 KiB` (`0x01`), steady-state `SQ_WAIT_IFETCH` is `19.98` (default), `19.58` (distance 1), `19.67` (distance 2), and `17.54` (distance 3) cycles/iteration. `SQC_ICACHE_HITS` slope is `20.0` and misses `0`. At `0xff`, per-wave fetch wait drops to `~13.0` cycles and per-wave wave cycles remain `~2045` cycles/iteration.
- At `64 KiB` (`0x01`), every iteration misses L0I: `SQC_ICACHE_MISSES` slope `515`, `SQC_ICACHE_HITS` slope `1`, `SQ_WAIT_IFETCH` `~31.9k` cycles/iteration (all prefetch distances), `SQ_WAVE_CYCLES` `~49.0k` cycles/iteration. At `0xff`, per-wave fetch wait `~19.6k` and per-wave wave cycles `~50.2k`.
- Hardware therefore shows no measurable steady-state benefit from `s_set_inst_prefetch_distance 1..3` on L0I-resident loops (differences are within run noise, except the small `~2.4`-cycle `4 KiB` distance-3 change). The dominant cliff is the `2 KiB -> 4 KiB` L0I/line retention boundary and the `>32 KiB` miss regime.

Model results:
- `s_set_inst_prefetch_distance` is decoded and tracked per wave (`PrefetchDistance`), with `s_clause`/prefetch state preserved in checkpoints. The gfx1151 model keeps demand block fetch (`InstPrefetchLines = 0`) because this hardware sweep shows no steady-state prefetch-distance effect and enabling software prefetch traffic distorted the shared L1I hit counters without changing wait. This is proposal E.
- Per-wave L0I tag tracking with `InstCacheMissCycles = 95` and `PrevInstLines = 16` gives:
  - `128 B`: `50.0` vs `49.9` cycles, `5.0` vs `5.0` fetch wait.
  - `512 B`: `146` vs `149` cycles, `5.0` vs `4.3` fetch wait.
  - `2048 B`: `530` vs `530` cycles, `5.0` vs `5.0` fetch wait.
  - `4096 B` (`0x01`): `1056` vs `1058` cycles, `20.0` vs `20.0` fetch wait, `0` miss vs `0`. L1I hits `34` vs `20` (counter mapping gap, proposal E).
  - `64 KiB` (`0x01`): `48,716` vs `49,017` cycles (`-0.6%`), fetch wait `31,807` vs `31,856`, L1I misses `496` vs `515` (`-3.7%`, inside 5%). L1I hits `17` vs `1` (mapping gap).
- Remaining Study 4 residuals (proposal E): small-footprint `0xff` wave cycles are `+6..13%` high (`fp128 73` vs `64.5`, `fp512 268` vs `252.9`) because the model advances two lockstep waves through correlated fetch/branch bubbles. `0xff` `4 KiB`/`64 KiB` per-wave fetch wait differs because hardware shares fetch-service status across waves while the model charges each wave independently, and hardware `SQC_ICACHE_HITS`/`MISSES` counts L0I-to-shared-L1I traffic whereas the model's `L1ICache` is the per-CU L0I proxy, so model `L1ICache` hit counts do not map one-to-one at `4 KiB`/`64 KiB`.

## Model Changes and Validation

Timing model changes made by this probe:
- `amd/timing/cu/scalarunit.go`: one-cycle RDNA 3.5 scalar ALU retirement. Scalar-memory instructions use a two-cycle issue path. `amd/emu/gcn3/alusopk.go` `s_getreg_b32` reports `SHADER_CYCLES` from timing state and emulator remains functional.
- `amd/timing/cu/branchunit.go` + `computeunit.go`/`cubuilder.go`: per-SIMD RDNA 3.5 branch units, one-cycle branch retirement, and per-SIMD branch state.
- `amd/timing/cu/scheduler.go`/`scheduler_timing.go`/`scoreboard.go`: `saluResultLatency = 2`, `SCCToBranchCycles = 12`, scalar sticky issue with one-cycle switch bubble, `s_getreg_b32` drain, `s_delay_alu` non-stalling one-cycle issue, RDNA 3.5 `s_sleep`/`s_wakeup`, `s_setprio` priority-aware slot selection, `s_set_inst_prefetch_distance`, and per-field `s_waitcnt_depctr` producer deadlines.
- `amd/insts/decodetable_rdna35.go` + `amd/emu/`: SOPP `s_sleep` (3), `s_wakeup` (52), `s_code_end` (31), plus functional no-op handling and disassembler tests.
- `amd/timing/cu/instfetch.go` + gfx1151 builder: per-wave L0I direct-mapped tag check with `InstCacheMissCycles = 95`, `PrevInstLines = 16`, `WithL1IBankLatency(10)`, L0S bank latency 6, and per-wave prefetch-distance state.
- `amd/timing/cu/wavefrontstatetracker.go`: active SALU/VALU behind a load, special instructions, and blocked `s_waitcnt_depctr` attribution.

Validation summary:
- `go test ./...` and `golangci-lint run ./... --timeout=10m` are clean (including new `issue_scale_test.go`, disassembler and SOPK tests).
- `wmma_dualwave_scheduler`: all 54 cells pass the exact busy/wave gates (`MAPE busy 1.01%`, `wave 0.81%`. Worst `+2.40%` busy, `+4.83%` multi-wave) with zero deterministic instruction/count or steady L0I traffic deltas.
- `compare_issue_scale.py` passes the Study 1 gates except the documented small residual cells above, Study 2 sleep and different-SIMD clause/priority cells, all Study 3 field slopes within one cycle except `sa_sdst` `f8`, and Study 4 `0x01`/64 KiB main gates. It reports the remaining failures explicitly rather than hiding them.
- Load-use regression: the new scalar/branch pipeline and L0S/L0I changes alter `load-use-delay-probe.md` model slopes (for example baseline `0x01 loads=1` model `485` vs hardware `533`, and Study 2 `ring=64` model `432` vs hardware `503` with the accepted VALU latency 4). The old model matched those cells only because its legacy three-cycle scalar unit compensated for additional hardware scalar/front-end occupancy (including `s_getreg`/timer and mixed-unit dependencies) that is not yet separately represented. Proposal A is to isolate those mixed SALU/VALU/branch forwarding and timer-read costs with a dedicated Study 3-style dependency probe before retuning `compare_load_use.py`. The alternative is to keep the old scalar pipeline only for non-issue-scale kernels, which violates the unified-model rule.

## Remaining Proposals

- Proposal A (scalar/branch absolute residuals and load-use regression): the one-cycle scalar pipeline is required by Study 1a/1b, but load-use and `salu_dep` mask `0xff` still need the exact cross-unit scalar/branch occupancy measured by hardware. Candidate mechanisms are SGPR result latency into VALU/branch operands and per-wave `s_getreg`/timer issue cost. Calibrate with an explicit SALU->VALU/SALU->branch dependency probe rather than reintroducing the legacy three-stage scalar unit.
- Proposal B (clause same-SIMD arbitration): during a clause the hardware arbiter allows only a limited set of issue slots per SIMD. The current model's non-rotating per-unit issue overlaps clauses and branch/fetch bubbles differently. Either model one total issue per SIMD or persist the clause owner's lock through its scalar/branch/fetch boundary. The four candidate lock variants were tested and their residuals are recorded in this document.
- Proposal C (priority arbitration): same-SIMD VALU priority ratio matches (`1.50` vs `1.47`), but SALU priority ratio (`1.65` vs `1.50`) and absolute priority cycles differ. Calibrate priority preemption cost and sticky-wave transitions against the hardware timer traces before selecting a rule.
- Proposal D (`sa_sdst` `f8`): hardware `sa_sdst` rises from `36` to `39` cycles at 8 independent fillers while the model stays at `36`. Verify whether this is filler issue saturation or an outlier with additional hardware repeats and gate on a one-cycle tolerance only after confirming the slope.
- Proposal E (Study 4 L0I/prefetch): add an explicit per-CU L0I component (with shared fetch-service state and L0I-to-L1I counters) or extend the model with shared wave fetch throttling, then map `SQC_ICACHE_HITS/MISSES` directly. Hardware shows no steady-state prefetch-distance benefit on `128 B-4 KiB` loops, so either keep demand-only fetch with prefetch-distance state (current) or add software prefetch traffic with a separate counter view. The small-footprint `0xff` cycle residual and `0xff` fetch-wait sharing need the shared-fetch model.
