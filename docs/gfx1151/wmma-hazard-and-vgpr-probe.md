# WMMA Hazard, `s_delay_alu`, and VGPR-Port Arbitration Microkernel Results

## Status

Complete. The unified `-gpu gfx1151` timing model passes the tracked `wmma-hazard` timing gate (`26/26` curated Study A and Study B1 cases, `0` failures) alongside all other Phase 1 timing gates (`lds`, `wmma`, `load-use`, `issue-scale`, and `load-wmma`). All interim approximations (`wmmaPipeDepth = 4`, phenomenological `33.33` mod-3 cadence, completion-based `s_delay_alu` on `v_wmma`, and the broken `wmmaVGPRWindowPeriod = 3` / `wmmaVGPRWindowStallCycles = 3` LDS-return lockout trap) have been removed and replaced with fixed-capacity, silicon-measured RDNA 3.5 mechanisms.

## Purpose

This microkernel was split out from `load-wmma-dualwave-scheduler.md` and `lds-fragment-probe.md` to isolate two entangled intra-SIMD WMMA execution-core mechanisms with zero off-WGP memory noise:
- `s_delay_alu VALU_DEP_1..4` release semantics after `v_wmma`, shared WMMA/VALU post-issue FIFO capacity, in-pipe VGPR RAW hazards, `VALU -> WMMA` datapath switching, and `SQ -> SP` SALU backpressure (`SQ_WAIT_INST_SCA`).
- Same-SIMD `v_wmma` VGPR-port arbitration against pure peer `ds_load_b128`, `ds_load_b32`, `ds_store_b128`, and `global_load_b128` (L0V hit and warm MALL) with zero VALU instructions in the peer loop.

## Location and probe structure

- Kernel and hardware harness: `amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe/hip/wmma_hazard_and_vgpr_probe.hip.cpp` and `build.sh`
- Functional and timing simulator harness: `amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe/main.go`
- Tracked gate assets: `amd/tests/deterministic/gfx1151/timing_gates/manifests/wmma_hazard_models.json`, `references/wmma_hazard.json`, and `compare_wmma_hazard.py`

All kernels verify deterministic per-wave checksums on both hardware and the emulator. Study A contains 26 inline-asm kernels covering burst depth (`B = 1, 2, 4, 6`) and `s_delay_alu VALU_DEP_1..4` placement (`A1`), consumer hazard classes (`A2`: independent WMMA, independent VALU, dependent VALU, D-to-A/B WMMA), and trailing SALU/`v_mov` bursts (`A3`) at `0x01` (1 wave/SIMD) and `0x11` (2 waves/SIMD). Study B1 pairs a pure 4x-WMMA wave against 8 pure non-VALU peer kernels across same-SIMD (`0x11`), sibling-SIMD (`0x03`), and cross-CU (`0x05`) controls (`46` hardware configurations). Study B2 sweeps 20 barrier-synchronized phase offsets (`phase = 0..32`) for `ds_load_b128`, `ds_store_b128`, and `global_load_b128` (`173` hardware configurations).

## Hardware measurement results

All hardware measurements ran on a verified-idle GPU (`gpu_busy_percent == 0`, no active ROCm processes) at fixed `1500 MHz` SCLK under `gpu_clock.sh`, using steady-state repeat slopes `M(1024) - M(256)` (`dR = 768`) for PMCs and in-wave `HW_REG_SHADER_CYCLES` timers, paired with warm `1500 MHz` ATT traces (`--grid-x 20`, `--kernel-iteration-range`).

### Study A1: Shared 8-entry post-issue FIFO and two-stage `s_delay_alu`

- No separate 4-entry WMMA FIFO: up to 8 WMMAs/VALUs occupy one shared per-SIMD post-issue FIFO (`valuPostIssueDepth = 8`), organized as a 5-entry execution queue (`valuDelayTrackedDepth = 5`) fed by a 3-entry front-end staging buffer.
- Two-stage `s_delay_alu VALU_DEP_1..4` release: when fewer than 5 credits precede the producer (`k < 5`, uncongested), `s_delay_alu` releases at `issue + opDelayLatency` (`+9` cycles for `v_wmma`, `+5` for 1-pass VALU/VOPD, `+8` for 4-pass quarter-rate VALU). When `k >= 5` (congested), the producer enters the 3-entry front-end buffer and `s_delay_alu` releases only after the oldest execution-queue entry frees (`VALUCredits[k-5].FreeCycle + 7 - (9 - opDelayLatency)`). This explains both zero `s_delay_alu` wait on uncongested `staged w2` (`23` cycles between C-reuse WMMAs) and multi-WMMA `SQ_WAIT_DELAY_ALU` vs `SQ_WAIT_INST_VALU` splits (`a1_b1_dly1hd_m01 = 10/0`, `a1_b2_dly1md_m01 = 42/0`, `a1_b4_dly2md_m01 = 107/2`, `a1_b6_dly1md_m11 = 209.3/476.6`).
- Per-wave 4-entry `s_delay_alu` tracker saturation: each wave tracks up to 4 VALU/WMMA dependencies (`VALU_DEP_1..4`). When a single wave owns `>= 5` in-flight credits, its `VALU_DEP_2..4` rules saturate to the newest producer (`RecentVALUReadyCycles[0]`), matching `a1_b6_dly4md_m01` (`dly = 106, val = 69`) vs `a1_b6_dly4md_m11` (`dly = 162.4, val = 520.1`).
- Exact WMMA pipe interval (`33` vs `34` cycles): independent or cross-wave `A == B` WMMAs execute in `33` cycles (`a1_b1_nodly_m11 = 66`, `a2_indep_wmma_0_m01 = 66`, `a2_indep_wmma_1_m11 = 132`). Consecutive same-wave C-reuse WMMAs (`a1_b1_nodly_m01 = 34`, `a1_b2 = 68`, `a1_b4 = 136`, `a1_b6 = 204`) OR WMMAs with distinct `A != B` matrix operands (`dab-512` ATT and `s3_frag_wmma1_mffff` ATT both prove cross-wave `A != B` takes `34` cycles) execute in `34` cycles. This replaces the earlier `33.33` average heuristic.

### Study A2: In-pipe VGPR RAW hazards and `VALU -> WMMA` switch

- In-pipe VGPR RAW bypass: `WMMA -> VALU` and `WMMA -> WMMA` (D-to-A/B) VGPR RAW dependencies bypass Stage-1 scoreboard stalls and issue into the shared FIFO (`dep_valu_0_m11` ATT shows `v_add_f32` `stl = 0`), waiting inside the execution pipe until WMMA writeback (`completion + 6`, `wmmaWritebackTailCycles = 6`). WMMAs read A/B/C operands `3` cycles into their pipe (`wmmaOperandReadLeadCycles = 3`), producing `a2_dep_valu_0_m01 = 41` cycles (`33 + 6 + 5 - 3`), `a2_dep_valu_1_m01 = 41` (`dly = 17`), and `dab-128 = 71` cycles.
- Monotonic FIFO credit release: in `a2_dep_valu_0_m11` (`70` cy/iter, `val = 28.0, sca = 66.0`), the dependent VALU's private VGPR RAW wait delays its own execution without delaying FIFO credit release or stalling co-resident waves.
- One-cycle `VALU -> WMMA` shared-pipe switch (`wmmaVALUSwitchCycles = 1`): transitioning from a non-WMMA VALU back to WMMA on a busy SIMD pipe adds 1 turnaround cycle (`a2_indep_valu_1_m01 = 35` cy, `chain-256` ATT `17482 -> 17517 -> 17552 = 35` cy/pair). An independent VALU between same-wave WMMAs does not break `C`-accumulator forwarding unless it overwrites the accumulator VGPR range.

### Study A3: Staging-slot-owner-only `SQ -> SP` SALU backpressure

- When all 8 post-issue vector credits are full, ONLY the wave owning the 8th (staging) credit slot (`VALUCredits[7]`) stalls at `SQ_WAIT_INST_SCA` on its next SALU instruction. Peer waves and subsequent SALUs are unblocked.
- Verified across single-wave (`a1_b1_nodly_m01: sca = 11`, `a1_b2_nodly_m01: sca = 33`, `a3_salu_w1_vmov7_m01: t = 45, sca = 12`), dual-wave (`a1_b1_nodly_m11: sca = 64`, `a1_b6_dly1md_m11: sca = 61.9`, `a2_dep_valu_0_m11: sca = 66`, `a3_salu_w2_vmov7_m11: t = 148.0, val = 149.4, sca = 6.6`), and Study B1 peer waves (`0` SALU stall on non-VALU peers).

### Study B1 and B2: Priority-preserving same-SIMD VGPR-port arbitration

| Study B1 case (4x WMMA baseline `136.00` cy) | Mask | HW WMMA cy | Slip vs alone | HW peer cy | Peer delta | Model WMMA cy | Model peer cy |
|---|---|---:|---:|---:|---:|---:|---:|
| `b1_wmma_alone` | `0x01` | 136.00 | +0.00 | - | - | 136.00 | - |
| `b1_ds_ld128_n4_same_wmma` | `0x11` | 136.96 | +0.96 | 380.16 | +0.16 | 137.00 | 376.44 |
| `b1_ds_ld128_n8_k4_same_wmma` | `0x11` | 138.18 | +2.18 | 380.00 | +0.00 | 138.16 | 376.09 |
| `b1_ds_ld128_n4_sib_wmma` | `0x03` | 136.00 | +0.00 | 380.00 | +0.00 | 136.00 | 375.00 |
| `b1_ds_st128_n4_same_wmma` | `0x11` | 136.50 | +0.50 | 312.00 | +0.00 | 136.53 | 305.03 |
| `b1_gld128_l0v_n4_same_wmma` | `0x11` | 136.59 | +0.59 | 336.06 | +0.06 | 136.66 | 323.59 |

- Strict peer VGPR-port priority: across all 46 Study B1 cases (including `ds_ld128_n1/n4/n8/n8_k4`, `ds_ld32_n4`, `ds_st128_n4/n8`, `gld128_l0v_n1/n4`, and `gld128_mall_n1/n4`) and all 173 Study B2 phase sweeps, peer LDS/VMEM waves experience zero VGPR-port deferral (`dPeer <= 0.17` cy, `dLGKM = 0.0`, `dVMVS = 0.0`). This disproves the earlier `wmmaVGPRWindowPeriod = 3` / `wmmaVGPRWindowStallCycles = 3` LDS-return deferral model.
- Contiguous 5-cycle same-SIMD WMMA VGPR window: Study B2 (`ds_ld128_same_p1_0`) shows `+1.0` cycle WMMA slip (`118 -> 119` cy) strictly inside one contiguous 5-cycle window `[Start+8, Start+13)` (colliding phases `{7, 9, 10, 11, 12}`), never periodic mod-3. Sibling-SIMD (`0x03`) and cross-CU (`0x05`) controls produce `0.00` WMMA slip.
- Honest re-evaluation of `lds-fragment-probe` `s3_frag_wmma1_d0_p144_mffff:SQ_WAIT_CNT_LGKM`: 4-SIMD warm ATT captures on `s3_frag_wmma1_mffff` show `sm2 = 45.8` and `sm3 = 45.1` cycles/wave/iter (matching the model's `44.5`), while `sm0 = 54.8` and `sm1 = 59.5` settle into a heavier sibling-SIMD LDS queueing basin (average `51.3 * 16 = 821` vs PMC `803.8`). The earlier apparent closure had been an artifact of the unphysical mod-3 LDS-return bounce trap. `s3_frag_wmma1_d0_p144_mffff:SQ_WAIT_CNT_LGKM` is restored as a documented basin residual in `compare_lds_fragment.py`, while its cycle slope passes at `136.0` vs `140.1` (`-2.9%`).

## Implemented timing model

All mechanisms live on the unified `-gpu gfx1151` path with plain Akita v5 checkpoint-serializable state and a strictly read-only `WavefrontStateTracker`:
- `amd/timing/cu/valu_timing.go`: silicon-measured primitives `wmmaPipeInterval = 33`, `wmmaCReuseExtraCycles = 1`, `wmmaVALUSwitchCycles = 1`, `wmmaWritebackTailCycles = 6`, `wmmaOperandReadLeadCycles = 3`, `wmmaDelayALULatency = 9`, `valuDelayTrackedDepth = 5`, `valuDelayQueueTailCycles = 7`, `wmmaVGPRWindowStart = 8`, and `wmmaVGPRWindowWidth = 5` (removing `wmmaPipeDepth = 4`, `wmmaResultLatency = 35`, `wmmaDistinctOperandCycles = 1`, and the mod-3 window/stall constants).
- `amd/timing/cu/state.go`: replaces `WMMACompletions`/`WMMAStarts`/`WMMACollision`/`WMMAPipeSequence`/`VALUCreditFree` with plain `WMMAPipe []WMMAPipeEntry`, `VALUCredits []VALUCreditEntry`, `LastWMMAWF`, `LastWMMADstReg`, `LastWMMADstRegCount`, and `LastOpWasVALU`.
- `amd/timing/cu/simdunit.go`: unified 2-stage `valuDelayALUReady` shared by `reserveWMMA` and queued `chargeVALUInstruction`, staging-slot-owner-only `canAcceptSALUFromVALUQueue{,At}`, monotonic FIFO credit advancement for queued in-pipe RAW VALUs, `VALU -> WMMA` 1-cycle switch turnaround with C-accumulator forwarding across non-overwriting VALUs, and priority-preserving `noteVGPRPortAccess` (`[Start+8, Start+13)`) slipping `WMMAPipe`, `WMMAPipeReady`, `VALUCredits`, `VALUFIFO`, and `VA_VDSTNotBefore` together.
- `amd/timing/cu/rdna35ldsunit.go`: removes LDS load-return deferral. `retireReturns` notifies `simd.noteVGPRPortAccess(nowCycle, true)` with zero peer stall.
- `amd/timing/cu/scoreboard.go`, `scheduler.go`, `scheduler_timing.go`, `issuearbiter.go`, `wavefrontstatetracker.go`: in-pipe `WMMA -> VALU`/`WMMA` VGPR RAW bypass, VOPD operands in `VALUDependencyCycle`, `WMMADependencyCycle(..., skipSrc2)`, `waveWMMAPipeWritebackReady` in `s_waitcnt_depctr`, per-wave `s_delay_alu` tracker saturation (`delayALURuleReadyForWave`), and guarded `isLDSOrVMemWrite` VGPR-port notification on issue.

## Validation results

- `go build ./...`, `go test ./internal/architecture`, targeted Go tests (including unit and checkpoint regression tests in `amd/timing/cu/wmmapipe_test.go`, `wmma_vgpr_test.go`, `checkpoint_test.go`, `issue_scale_test.go`), and `golangci-lint run ./... --timeout=10m` pass (`0` issues).
- Anchored Feather hardware-oracle matrices (`run_matrix.sh mm_fp16 anchored` and `scaled_mm anchored`) pass bit-for-bit.
- Centralized timing gates (`./amd/tests/deterministic/gfx1151/run_timing_gates.sh --jobs 20`) pass across all six probes:
  - `wmma-hazard`: `26/26` cases pass (`0` failures. All 19 Study A cycle slopes within `0.5%`, wait attributions exact or within tolerance, all 7 Study B1 cases and all 3 structural invariants pass).
  - `wmma`: `54/54` cells pass with 54-cell MAPE improved from `1.23%` busy / `0.93%` wave to `0.68%` busy / `0.67%` wave (`base-128..1024`, `valu-128..1024`, `chain-128..1024`, and `novopd-128..1024` all within `0.22%` busy error. Stage-1/Stage-2 wait split closed on `base` and `novopd`).
  - `load-wmma`: `33/33` cases pass with `0` failures, `0` warnings, and `0` known residuals (`staged_mff_p144_w2/w3_lockstep` dropped from `+6.0%/+5.7%` busy error to `+2.0%/+2.0%` and barrier wait dropped from `409.5/496.6` to `329.4/337.5` vs HW `322.1/323.6`. Both former `KNOWN_RESIDUALS` removed from `compare_load_wmma.py`).
  - `lds`: `420` cycle cells, `1611` PMC checks, `15` focused Study 2/4 gates pass (`0` failures, `4` hardware-proven documented residuals).
  - `load-use` and `issue-scale`: pass with zero regressions.

## Reproduction commands

```bash
./amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe/hip/build.sh
./amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe/hip/build/wmma_hazard_and_vgpr_probe \
  --kernel wmma_hz_creuse_b2_dly1mid_kernel --grid-x 1 --wg-x 32 --mask 0x01 \
  --repeat-groups 32 --warmup 1 --iters 1

go run ./amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe \
  -disable-rtm -arch rdna35 -kernel wmma_hz_creuse_b2_dly1mid_kernel \
  -grid-x 1 -wg-x 32 -mask 0x01 -repeat-groups 32

./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes wmma-hazard
```
