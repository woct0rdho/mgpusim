# GFX1151 / RDNA3.5 Support Plan

## Goal

Add enough RDNA3.5 support to MGPUSim to run real `gfx1151` HIP kernels from this machine, then turn that into a timing model that is useful for bottleneck analysis and optimization work.

The practical bring-up order is:

1. functional emulation for a small RDNA3.5 subset
2. FP16 full-kernel bring-up
3. mixed-precision kernel bring-up
4. rough `gfx1151` timing platform
5. calibrated timing plus AI-facing bottleneck analysis outputs

## Current Status

### Completed Foundations

- Architecture selection:
  - explicit `RDNA35` architecture target exists
  - runner accepts `-arch rdna35|gfx1151`
- Wave32 groundwork:
  - wavefront size is explicit in the kernel model
  - wavefront size is threaded through launch requests
  - emulation VGPR allocation and lane iteration are no longer hardcoded to 64 everywhere
- Timing CU scaffolding:
  - timing CU config is no longer fully hardcoded to a fixed CU shape
  - VGPR allocation masks are wave-size aware
  - vector memory unit no longer hardcodes a 4-SIMD execution width
  - there is an initial `-gpu gfx1151` timing skeleton
- Bring-up tooling:
  - external HSACO runner exists at `amd/tests/deterministic/hsaco_runner/main.go`
  - raw `[]byte` kernargs now work in the driver launch path
  - dedicated FP16 bring-up fixture exists at `amd/tests/deterministic/mm_fp16_gfx1151/main.go`
- Early ISA support:
  - `s_setprio` is implemented as a functional no-op
- Decoder plumbing:
  - disassembler setup is now architecture-aware instead of relying only on `IsCDNA3`

### Current Blockers

- RDNA3.5-specific decode overrides are still missing.
  - `gfx1151` instructions can still decode under legacy GCN/CDNA assumptions.
- The FP16 fixture now launches with real buffers and packed kernargs, but execution still wanders to an unmapped address.
  - The current failing address (`0x9b80`) is outside the allocated A/B/bias/output ranges, which strongly suggests a remaining decode or execution-semantics gap rather than argument plumbing.
- The FP16 and mixed-precision kernels still need the real emitted ISA subset:
  - `s_clause`
  - `s_delay_alu`
  - `buffer_gl0_inv`
  - `VOPD` / `v_dual_*`
  - `v_wmma_f32_16x16x16_f16`
  - memory-op coverage for the emitted DS and global instructions
- The `gfx1151` timing platform is only a runnable skeleton.
  - it still reuses older topology and memory assumptions
  - it is not yet accurate enough for bottleneck conclusions

### Verification Summary

The following checks passed during the work completed so far:

- `go test ./amd/kernels`
- `go test ./amd/arch ./amd/samples/runner/...`
- `go test ./amd/timing/cp/internal/resource`
- `go test ./amd/emu/cdna3`
- `go build ./amd/insts ./amd/driver ./amd/emu ./amd/timing/cu ./amd/samples/runner/... ./amd/samples/runner/timingconfig/...`
- `go build ./amd/tests/deterministic/hsaco_runner`
- `go build ./amd/tests/deterministic/mm_fp16_gfx1151`

Known unrelated test issues still exist in some packages because of missing generated mocks.

## Target Hardware And Workloads

### Hardware Target

From `rocminfo` and `~/ComfyUI-FeatherOps/doc/GFX1151_REFERENCE.md`:

- ISA: `gfx1151` / RDNA3.5
- GPU: Radeon 8060S
- 40 CUs / 20 WGPs
- 2 SIMD32 per CU
- wave32 default
- 16 waves per SIMD
- 1536 VGPRs per SIMD
- 106 SGPRs per CU
- 64 KB LDS per CU
- 128 KB LDS per WGP

### Bring-Up Ladder

Use the simplest useful workload first:

1. synthetic RDNA3.5 microkernels
2. FP16 full kernel from `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
3. mixed-precision kernel from `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

Why FP16 comes first:

- it still exercises the common RDNA3.5 substrate:
  - wave32
  - WMMA
  - VOPD
  - barriers
  - LDS and global vector traffic
  - scalar control ops such as `s_setprio`
- it avoids the mixed-precision-specific `v_perm_b32` and FP8 unpack path
- it is the best first full-kernel target for visible progress

## Actual ISA Requirements

### FP16-First Common Subset

This is the first full-kernel target.

- `v_wmma_f32_16x16x16_f16`
- `v_dual_mov_b32`
- `v_dual_mul_f32`
- `v_dual_add_f32`
- `v_dual_and_b32`
- `v_dual_lshlrev_b32`
- `v_dual_add_nc_u32`
- `global_load_b128`
- `global_store_b128`
- `ds_load_b128`
- `ds_store_b128`
- `ds_store_b16_d16_hi`
- `s_waitcnt`
- `s_barrier`
- `s_setprio`
- `s_clause`
- `s_delay_alu`
- `buffer_gl0_inv`

### Mixed-Precision Add-On Subset

After FP16 works:

- `v_perm_b32`
- `global_load_u16`
- FP8 unpack and mixed-precision-specific code paths

## Immediate Next Steps

These are the next concrete implementation steps in order.

### 1. RDNA3.5 Control Decode And Functional No-Ops

Goal:

- eliminate low-risk control-op blockers before touching WMMA or VOPD

Work:

- add decode-table support for `s_clause`
- add decode-table support for `s_delay_alu`
- add decode support for `buffer_gl0_inv` if it is reachable through the current decode path
- implement all three as functional no-ops first
- add decode and emulation tests using real instruction words from `gfx1151` disassembly

Success criteria:

- the FP16 kernel runs past these control instructions without panicking

### 2. VOPD Decode And Execution Subset

Goal:

- support the dual-issue VALU forms already emitted by the FP16 kernel

Work:

- add RDNA3.5-specific decode support for `VOPD`
- implement the emitted `v_dual_*` subset
- preserve RDNA3.5 read-before-write behavior across both halves
- add focused unit tests plus a tiny VOPD-only microkernel

Success criteria:

- the FP16 kernel advances to the next unsupported instruction after `VOPD`

### 3. WMMA Functional Implementation

Goal:

- support the first real matrix core operation used by the FP16 kernel

Work:

- implement `v_wmma_f32_16x16x16_f16` for wave32
- model the exact fragment mapping needed by the emitted kernel
- add small hand-checked tests and a WMMA-only microkernel

Success criteria:

- WMMA instructions execute functionally correctly for small tiles

### 4. Remaining FP16 Memory-Op Bring-Up

Goal:

- finish the minimum DS/global-memory subset needed by the first FP16 config

Work:

- confirm existing support for `ds_load_b128`, `ds_store_b128`, `global_load_b128`, and `global_store_b128`
- fix any semantic gaps found by the FP16 harness
- explicitly validate `ds_store_b16_d16_hi`

Success criteria:

- one fixed FP16 kernel configuration runs correctly on small matrices

### 5. Mixed-Precision Add-On Bring-Up

Goal:

- extend the FP16 bring-up into the real mixed-precision kernel family

Work:

- add `v_perm_b32`
- add `global_load_u16`
- add one small mixed-precision specialization and validate it

Success criteria:

- one fixed mixed-precision kernel configuration runs correctly on small matrices

## Remaining Functional Plan

### FP16 Functional Milestones

1. valid FP16 launch fixture exists
2. control no-ops work: `s_setprio`, `s_clause`, `s_delay_alu`, `buffer_gl0_inv`
3. `VOPD` subset works
4. WMMA works
5. one single-wave FP16 configuration is correct
6. multi-wave FP16 workgroups are correct

### Mixed-Precision Functional Milestones

1. `v_perm_b32` and `global_load_u16` work
2. one single-wave mixed-precision configuration is correct
3. representative mixed-precision config matrix is correct

## Remaining Timing Plan

### Near-Term Timing Work

The current `gfx1151` timing platform is only a skeleton. The next timing work should be:

1. make the `gfx1151` timing platform less `r9nano`-shaped
2. make WGP-aware resource accounting real
3. add RDNA3.5 front-end and issue modeling hooks
4. add instruction timing for WMMA, VOPD, LDS, and vector memory ops used by the kernels

### Timing Model Requirements

The timing model must eventually support:

- 20 WGPs / 40 CUs
- 2 SIMD32 per CU
- wave32 default
- 16 waves per SIMD
- 1536 VGPRs per SIMD
- WGP-aware LDS ownership and occupancy
- scheduler, fetch, decode, issue, LDS, and VMEM models that expose blocked reasons

### Calibration Order

Calibrate in this order:

1. synthetic microkernels
2. FP16 full kernel
3. mixed-precision kernel

Subsystem calibration order:

1. front-end and fetch
2. scalar scheduling effects
3. VOPD issue rules
4. WMMA latency and throughput
5. LDS path and bank behavior
6. global-memory path and cache behavior
7. workgroup barriers and WGP residency

## Bottleneck Analysis Requirements

The timing model is only useful for optimization if it explains bottlenecks, not just total runtime.

That means it must expose:

- per-wave blocked reasons
- queue occupancy
- fetch and decode pressure
- issue denials
- LDS and VMEM backpressure
- barrier and waitcnt stalls
- per-component utilization summaries

It must also support counterfactual experiments such as:

- more fetch bandwidth
- different issue rules
- reduced WMMA latency
- deeper LDS or VMEM queues
- lower cost for `v_perm_b32`

## AI Harness Implementation

The AI harness should be a structured compare-and-analyze layer, not a free-form log parser.

### Simulator Outputs

For each run, emit machine-readable artifacts such as:

- `manifest.json`
- `kernel_summary.json`
- `component_summary.json`
- `cycle_windows.jsonl`
- `wave_states.jsonl`
- `issue_events.jsonl`
- `fetch_events.jsonl`
- `mem_events.jsonl`
- `top_stall_pcs.json`
- `resource_occupancy.csv`

Core fields should include:

- kernel symbol
- launch and workgroup shape
- SGPR, VGPR, LDS, and wavefront size metadata
- total cycles and instructions
- issue utilization by class
- average active and ready waves per SIMD
- blocked-cycle breakdown by reason

### Hardware Ingestion

Normalize real-machine evidence into the same schema using:

- benchmark result files
- `rocprofv3 --kernel-trace --stats`
- PMC outputs
- ATT outputs when useful
- existing ablation results under `tmp_mixed_precision_analysis/`

Important rule:

- PC sampling and ATT are supporting evidence only
- the main calibration evidence should be runtime deltas, occupancy math, kernel-trace timing, and controlled ablations

### Tool Layout

Recommended layout:

- `tools/aiharness/README.md`
- `tools/aiharness/schema/`
- `tools/aiharness/run_sim.py`
- `tools/aiharness/ingest_rocprof.py`
- `tools/aiharness/compare.py`
- `tools/aiharness/report.py`

### AI Contract

For each experiment, the AI should receive:

- one normalized config record
- one normalized hardware summary
- one normalized simulator summary
- one differential report
- one uncertainty report

The harness should label claims as:

- measured
- inferred from differential experiment
- simulator-supported hypothesis
- weak hypothesis

## Risks And Notes

- RDNA3.5 should not be implemented as "more CDNA3".
- The compiler-emitted ISA matters more than the source-level builtin list.
- `VOPD`, `s_clause`, and `s_delay_alu` are mandatory for the real kernels, not optional polish.
- The FP16 kernel is the right first full-kernel target because it exercises the common substrate without the FP8 unpack path.
- The current timing skeleton is useful for scaffolding, not for trustworthy bottleneck conclusions.
- Some repository test packages still depend on missing generated mocks, so targeted builds and focused tests are currently more reliable than broad `go test` sweeps.
