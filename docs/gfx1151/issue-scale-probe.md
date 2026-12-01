# Issue-Scale Microkernel Plan

## Status

Proposed. Not implemented yet. This probe is the next focused study after the load-use consumer-isolation result.

## Why

The load-use burst probe now separates VMEM wait from consumer work. With no consumer VALU, the current model still grows from 38.8 to 68.6 cycles/load as one WGP goes from one to two waves per SIMD, while hardware stays at 32.5-33.1. The model's extra time is in `issue_wait_scalar` and `issue_wait_special`, not in VMEM wait or VALU arithmetic.

The logical timing CU is one WGP with four SIMD units, but it currently has one scalar pipeline and one special-instruction issue path. Hardware has two CUs per WGP. Before tuning VMEM ports or caches, establish how SALU, branch, special, and VALU issue scale with waves per SIMD.

## Kernel

A small deterministic kernel with one workgroup and configurable per-wave loops:
- `mode`: `salu`, `special`, `branch`, `valu`, `mixed`
- `ops-per-group`: 1-64
- `repeat-groups`
- `wg-x`: 32-1024 threads, giving 1-32 waves
- `load-mask`/`rol`-style wave selection for sparse populations
- WGP-mode and CU-mode binaries
- no global memory in the first matrix. Later add one fixed global load per group to measure overlap

The special loop should use the instructions the compiler actually emits: `s_waitcnt`, `s_clause`, `s_delay_alu`, `s_setprio`, and `s_mov`/`s_nop`. The scalar loop should vary dependency distance and SGPR/VCC writes.

## Measurements

Per active wave and per instruction:
- `SQ_BUSY_CYCLES`
- `SQ_WAVE_CYCLES`
- `SQ_WAIT_ANY`
- `SQ_WAIT_INST_SCA`
- `SQ_WAIT_INST_VALU`
- `SQ_WAIT_INST_BRANCH`
- `SQ_INSTS_SALU`
- `SQ_INSTS_VALU`
- `SQ_INSTS_BRANCH`
- ATT issue timestamps for 1/2/4/8 waves

The decisive matrix is 1, 2, 4, and 8 waves in WGP mode:
- if hardware issue cost per instruction stays flat from one to two waves per SIMD, the model needs two independent SALU/branch/special issue paths.
- if it doubles, the model's single path is correct and the residual is elsewhere.
- compare CU-mode results to separate two-CU packing from WGP-mode issue.

## Gate

Before returning to load-WMMA:
- SALU-only and special-only cycles/instruction within 5% at 1, 2, 4, and 8 waves.
- branch-only within 5%.
- mixed SALU/special within 7%.
- instruction counts exact.
- the model must not add per-wave cycles when hardware issue bandwidth is not saturated.

## Relation to load-WMMA

Load-WMMA will mix load waves, WMMA, SALU address generation, and special waits. If issue-scale is wrong, that microkernel will attribute scheduler contention to VMEM completion. Implement this probe and the two-CU issue model first.
