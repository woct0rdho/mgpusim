# Load and WMMA Dual-Wave Scheduler Microkernel Plan

## Purpose

This microkernel mixes load waves and WMMA waves in the same workgroup. It is the main focused target for studying scheduler-driven VMEM/compute overlap on gfx1151, where there is no `cp.async`-style software-managed copy path.

It isolates:
- `global_load_b128` execution and completion
- overlap between VMEM waves and WMMA waves
- the effect of the number and identity of active load waves
- wave lifetime and scheduler backpressure
- workgroup and WGP residency effects
- `s_waitcnt`, clauses, instruction prefetch directives, and priority behavior emitted around the loop

## Scope and Prerequisites

Isolated building blocks are calibrated before entering this probe (see `plan.md`): register-only WMMA/VALU/VOPD in `wmma-dualwave-scheduler.md`, single-WGP VMEM request/return and shared completion queues in `load-use-delay-probe.md`, two-CU scalar/branch/clause/priority/sleep-wakeup/L0I behavior in `issue-scale-probe.md`, and two-partition LDS bank conflicts, WMMA fragment lane duplication/pitch, and `s_barrier` cost in `lds-fragment-probe.md`.

With those components fixed, this probe owns combined VMEM + LDS + WMMA overlap and staging inside a WGP:
- the baseline global-load versus register-WMMA mix across active load-wave counts and CU/SIMD masks (`0..8`, `0x55`, `0xaa`, `0x0f`, `0xf0`)
- the matmul/attention staging loop (`global_load_b128` -> VGPR -> `ds_store` -> `s_barrier` -> LDS fragment `ds_load` -> `1/2/3` WMMAs per fragment, comparing `4` versus `8` load-issuing waves)
- schedule-policy sensitivity under overlap: static wave de-phasing versus lock-step barriers, `s_clause` load/LDS grouping versus WMMA starvation, `s_setprio` producer/consumer brackets, and `s_sleep`/`s_wakeup` rings

## Location

- Kernel: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/kernel.hip.cpp`
- Hardware harness: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/benchmark.cpp`
- Functional/timing simulator harness: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/main.go`
- Build script: `amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh`

## Parameters

- `mode`:
  - `overlap`: selected waves load. Remaining waves execute WMMA
  - `wmma-only`: all unselected waves execute WMMA
  - `load-only`: selected waves load. Other waves write zero
- `repeat-groups`: repeated work per wave
- `loads-per-group`: vector loads issued by each active load wave per group
- `load-wave-count`: number of leading load waves
- `load-wave-mask`: explicit low-eight-bit load-wave selection
- `grid-x`: number of workgroups

Explicit masks also encode each load wave's compact input rank so arbitrary wave selections read disjoint input regions.

## Current Progress

- Hardware and simulator harnesses verify deterministic output for load and WMMA roles.
- `s_set_inst_prefetch_distance` is decoded and treated as a functional no-op rather than a conditional branch.
- Wave32 multi-wave execution is correct in the functional launch path.
- Functional checks cover overlap, WMMA-only, load-only, count-based selection, and sparse masks.
- Final functional matrix passed on both hardware and the emulator:
  - all three modes
  - load-wave counts `0`, `1`, `7`, and `8`
  - masks `0x00`, `0x55`, `0xaa`, `0x81`, and `0x7e` in representative modes
  - 12 hardware cases and 12 emulator cases

Hardware profiling has also identified a workload regime where increasing active load waves beyond four extends wave lifetime disproportionately to the increase in instruction and memory traffic. Keep the detailed counter and ATT caveats in the profiler note rather than treating every profiler field as ground truth.

## Correctness Test

Build the hardware probe:

```bash
./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh
```

Run a small hardware overlap check:

```bash
./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build/benchmark_load_wmma_dualwave_scheduler \
  --repeat-groups 2 --loads-per-group 2 --grid-x 2 \
  --mode overlap --load-wave-mask 0x55 \
  --warmup 1 --iters 1
```

Run the matching functional-emulator check:

```bash
go run ./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler \
  -disable-rtm -arch rdna35 -verify \
  -repeat-groups 2 -loads-per-group 2 -grid-x 2 \
  -mode overlap -load-wave-mask 0x55
```

At minimum, changes to scheduling, VMEM, WMMA, launch handling, or wait instructions should rerun:
- `overlap`, `wmma-only`, and `load-only`
- `load-wave-count` values `0`, `1`, `7`, and `8`
- sparse masks such as `0x55` and `0xaa`

## Timing Questions

Once its four prerequisite probes pass their gates, this probe must answer:
- How many load waves overlap WMMA effectively within one WGP in both register-WMMA and LDS-staged-WMMA loops?
- Do the already-calibrated per-CU VMEM ports and shared in-order VMEM return queues reproduce both the synthetic `>4`-load-wave transition in global-load/WMMA loops and the `4`-load-wave optimum (without a cliff) in attention-shaped global-to-LDS-to-WMMA staging, without adding probe-fitted constants?
- Does exact CU/SIMD pairing of load and WMMA waves (`0x55` same-CU pairs versus `0x0f` split-CU versus `0x03`) alter overlap once active-wave count is controlled?
- How much of the register-WMMA (`~54 TFLOPS`) to LDS-staged (`~40 TFLOPS`) gap comes from VMEM-to-VGPR-to-LDS staging instructions, `s_barrier` skew, and LDS fragment port contention?
- Do static wave de-phasing, `s_clause` lengths, `s_setprio` brackets, and `s_sleep`/`s_wakeup` shift simulator throughput and wait counters (`SQ_WAIT_CNT_VMVS`, `SQ_WAIT_CNT_LGKM`, `SQ_WAIT_BARRIER`, `SQ_WAIT_INST_ANY`) in the same direction and magnitude as hardware?

## Next Steps

- Re-verify zero regressions on `placement_probe`, `wmma_dualwave_scheduler`, `load_use_delay_probe`, `issue_scale_probe`, and `lds_fragment_probe` before and after any overlap fix.
- Run PMC and throughput sweeps sequentially on a verified-idle GPU at `--target 2500` (matching the real sustained `SCLK : FCLK : UCLK` compute-to-memory overlap balance. Record `amd-smi metric --clock`), and use `--target 1500` for ATT captures to avoid SQTT token-FIFO stalls. Model explicit `SCLK` (`2.5 GHz`) vs off-SCLK (`MALL`/`LPDDR5X` real `ns`) domains in `gfx1151/builder.go` using the two-point 1500/2500 MHz decomposition recorded in `load-use-delay-probe.md` so `1500 MHz` and `2500 MHz` predictions come from the same physical latencies without refitting.
- Run the global-load/register-WMMA matrix (`load-wave-count = 0..8`, `0x55`, `0xaa`, `0x0f`, `0x81`, `0x7e`) against hardware PMCs and ATT without refitting isolated VMEM or WMMA parameters.
- Add the LDS-staged WMMA kernel mode (`global_load_b128` -> `ds_store` -> `s_barrier` -> `ds_load` -> `1/2/3` WMMAs per fragment) and validate both `4`- and `8`-load-wave schedules plus de-phasing/priority/clause/`s_sleep` variants.
- Carry the validated staging model into multi-WGP memory scaling (`cache-hierarchy-bw-probe.md`) and representative Feather `mm_fp16` tiles.
