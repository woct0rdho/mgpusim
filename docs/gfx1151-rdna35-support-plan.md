# GFX1151 / RDNA3.5 Support Plan

## Goal

Add enough RDNA3.5 support to MGPUSim to run a real `gfx1151` HIP kernel from this machine, then build an accurate timing model for that same machine using real profiling data.

## Progress Log

### Completed: Architecture Selection Plumbing

- Added an explicit `RDNA35` architecture enum to `amd/arch/arch.go`.
- Extended the runner flag parser to accept `-arch rdna35|gfx1151`.
- Wired the emulation GPU builder to carry `arch.RDNA35` explicitly instead of falling through as an unnamed default.
- Kept execution behavior unchanged for this step: RDNA3.5 still uses the generic emulation ALU until dedicated RDNA3.5 ISA support lands.

Verification note:

- `gofmt` was run on the touched Go files.
- Targeted `go test ./amd/arch ./amd/samples/runner/...` was attempted, but package setup was blocked by Go module download timeouts from `proxy.golang.org` in this environment.

### Completed: Wave32 Groundwork In Grid And Emulation State

- Added `amd/arch/rdna35.go` with an initial `RDNA35Config` that declares wave32 and RDNA3.5 SGPR defaults.
- Made kernel wavefront size an explicit property in `amd/kernels/grid.go` instead of an implicit hardcoded 64-lane assumption.
- Extended `amd/kernels/gridbuilder.go` so a launch can request a non-default wavefront size, while preserving the 64-lane default for existing callers.
- Updated emulation wavefront state in `amd/emu/wavefront.go` so the VGPR file is sized by the native wavefront lane count rather than always allocating for 64 lanes.
- Updated emulation register initialization in `amd/emu/computeunit.go` so per-lane initialization loops use the wavefront's actual lane count.

Verification note:

- `gofmt` was run on the touched Go files.
- `go test ./amd/kernels` passed.
- `go test ./amd/arch ./amd/samples/runner/...` passed after retrying the transient network failure.
- `go test ./amd/emu` still fails because of pre-existing missing mock symbols in `alu_flat_test.go` and `alu_test.go` (`MockPageTable`, `NewMockPageTable`), which is unrelated to this wave32 groundwork change.

### Completed: Wave32 Launch-Path Plumbing

- Added `WavefrontSize` to `amd/protocol/driverprotocol.go` so kernel launch requests can carry per-device wave size explicitly.
- Added `WavefrontSize` to driver device properties and internal device state.
- Updated `amd/driver/driver.go` so launch requests inherit wavefront size from the target device.
- Updated the dispatcher in `amd/timing/cp/internal/dispatching/dispatcher.go` so `KernelLaunchInfo` passes wavefront size into the grid builder.
- Updated the emulation system builder so `rdna35` GPUs register with wave32 while existing timing configs continue to register wave64.

Verification note:

- `gofmt` was run on the touched Go files.
- `go test ./amd/protocol ./amd/driver/... ./amd/timing/cp/internal/dispatching ./amd/samples/runner/...` surfaced pre-existing missing generated mock symbols in several test packages (`MockMemoryAllocator`, `MockPageTable`, `MockNamedHookable`, `MockPort`), rather than code errors in the modified sources.
- `go build ./amd/protocol ./amd/driver ./amd/driver/internal ./amd/timing/cp/internal/dispatching ./amd/samples/runner/...` passed.

### Completed: Lane-Count Cleanup In Timing Dispatch And ISA Debuggers

- Updated `amd/timing/cu/wfdispatcher.go` so timing-side VGPR work-item ID initialization uses the wavefront's actual lane count instead of a hardcoded 64 lanes.
- Updated `amd/emu/isadebugger.go` and `amd/timing/cu/isa_debugger.go` so VGPR dumps iterate over the configured wavefront lane count rather than always printing 64 lanes.

Why this step matters:

- Once wave32 launches are threaded through the grid builder, these hardcoded 64-lane loops would otherwise initialize or inspect non-existent lanes and make wave32 debugging misleading.

Verification note:

- `gofmt` was run on the touched Go files.
- `go build ./amd/emu ./amd/timing/cu` passed.

### Completed: Timing CU Config Cleanup And Wave-Aware VGPR Allocation

- Updated `amd/timing/cu/computeunit.go` so timing CUs expose stored configuration instead of hardcoded defaults for wavefront pools, VGPR counts, SGPR count, LDS size, and wavefront size.
- Updated `amd/timing/cu/cubuilder.go` to carry explicit `wavefrontSize` and `ldsByteSize` builder fields, to populate CU configuration from the builder, and to size wavefront pools by `simdCount` instead of a hardcoded 4.
- Extended `resource.DispatchableCU` with `WavefrontSize()` and updated timing-config CU wrappers in `r9nano` and `mi300a` builders to provide it.
- Updated `amd/timing/cp/internal/resource/curesourcepool.go` so VGPR allocation masks are sized by `wavefrontSize` rather than assuming each allocation unit always spans 64 lanes.
- Added `amd/timing/cp/internal/resource/curesourcepool_test.go` to verify that a wave32 CU gets twice as many VGPR allocation slots from the same physical VGPR count.

Verification note:

- `gofmt` was run on the touched Go files.
- `go test ./amd/timing/cp/internal/resource ./amd/samples/runner/timingconfig/...` passed.
- `go test ./amd/timing/cu` still fails because of pre-existing missing generated mocks in `computeunit_test.go` (`MockEngine`, `MockWfDispatcher`, `MockPort`, `MockSubComponent`), unrelated to this change.
- `go build ./amd/emu ./amd/timing/cu ./amd/samples/runner/timingconfig/...` passed.

### Completed: Vector Memory Unit SIMD-Count Cleanup

- Updated `amd/timing/cu/vectormemoryunit.go` so the vector memory unit processes up to the configured number of SIMD-backed instruction slots per cycle instead of a hardcoded 4.
- Kept a 4-wide fallback when a test CU has no SIMD units configured yet, so existing zero-config test scaffolding still behaves the same.

Verification note:

- `gofmt` was run on the touched Go files.
- `go build ./amd/timing/cu` passed.

### Completed: Shader Array Builder CU-Config Plumbing

- Extended `amd/samples/runner/timingconfig/shaderarray/builder.go` so timing platforms can now pass `simdCount`, `sgprCount`, `ldsByteSize`, and `wavefrontSize` into timing CUs instead of only `wfPoolSize` and `vgprCount`.
- This makes the shared timing builder capable of expressing a future RDNA3.5-shaped CU without copying more one-off builder logic into every GPU package first.

Verification note:

- `gofmt` was run on the touched Go files.
- `go build ./amd/samples/runner/timingconfig/...` passed.

### Completed: Initial GFX1151 Timing Skeleton

- Extended runner parsing and timing configuration selection so `-gpu gfx1151` is now recognized.
- Added a first `gfx1151` timing path in `amd/samples/runner/timingconfig/builder.go` using the existing `r9nano` GPU topology builder with RDNA3.5-shaped CU parameters.
- Extended `amd/samples/runner/timingconfig/r9nano/builder.go` so it can override per-shader-array CU shape, including SIMD count, wavefront size, SGPR count, LDS size, and VGPR counts.
- The initial `gfx1151` skeleton currently models:
  - 40 CUs as `20` shader arrays with `2` CUs each
  - `2` SIMDs per CU
  - wave32
  - `16` waves per SIMD
  - `1536` VGPRs per SIMD
  - `106` SGPRs per CU
  - `64 KB` LDS per CU

Current limitation after this step:

- This is only a runnable skeleton. It still reuses the older `r9nano`-style GPU topology and memory hierarchy, and it does not yet model RDNA3.5-specific front-end, scheduler, cache, or APU memory behavior accurately.

Verification note:

- `gofmt` was run on the touched Go files.
- `go build ./amd/samples/runner/... ./amd/samples/runner/timingconfig/...` passed.

This plan is intentionally split into two phases:

1. Functional subset first
2. Accurate timing second

The first phase should target the real workload in `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu` and the compiled `gfx1151` code object embedded in `~/ComfyUI-FeatherOps/kernel/hip/build/scaled_mm_hip_ext/hip_kernel.cuda.o`.

## What The Target Workload Actually Needs

### Hardware target

From `~/ComfyUI-FeatherOps/doc/GFX1151_REFERENCE.md` and `rocminfo` on this machine:

- ISA: `gfx1151` / RDNA3.5
- GPU: Radeon 8060S
- 40 CUs / 20 WGPs
- wave32 is the normal mode for this kernel
- 2 SIMD32 per CU, 4 SIMD32 per WGP
- 64 KB LDS per CU, 128 KB LDS per WGP
- 16 waves per SIMD
- 1536 VGPRs per SIMD
- WMMA latency reference: about 32 cycles

### Source-level requirements from `hip_kernel.cu`

The kernel source itself already constrains the minimum subset:

- wave32 only (`kWaveSize = 32`)
- WMMA builtin: `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`
- `__builtin_amdgcn_perm`
- LDS-backed shared memory
- `__syncthreads()`
- scalar priority changes via `asm volatile("s_setprio ...")`
- 128-bit vectorized global and LDS traffic through `uint4`
- BF16 data movement for `scale`, `bias`, and output

### Compiled `gfx1151` instruction mix

Extracting the embedded device ELF from `.hip_fatbin` and disassembling it shows that the compiler emits more than the source explicitly names. The functional subset must therefore cover the real generated ISA, not just the C++ source.

Observed instructions in the generated `gfx1151` code object include:

- `v_wmma_f32_16x16x16_f16`
- `v_perm_b32`
- `v_dual_mov_b32`
- `v_dual_mul_f32`
- `v_dual_add_f32`
- `v_dual_and_b32`
- `v_dual_lshlrev_b32`
- `v_dual_add_nc_u32`
- `global_load_b128`
- `global_store_b128`
- `global_load_u16`
- `ds_load_b128`
- `ds_store_b128`
- `ds_store_b16_d16_hi`
- `s_waitcnt`
- `s_barrier`
- `s_setprio`
- `s_clause`
- `s_delay_alu`
- `buffer_gl0_inv`

This is the critical scoping result: `VOPD`, `S_CLAUSE`, and `S_DELAY_ALU` are not optional future optimizations for this workload. The compiler already depends on them.

## Current MGPUSim Gaps

The repo is still centered on GCN3 and partial `gfx942` support.

Current structural mismatches:

- `amd/arch/arch.go` only defines `GCN3` and `CDNA3`
- `amd/samples/runner/flag.go` only accepts `gcn3` and `cdna3|gfx942`
- `amd/kernels/gridbuilder.go` hardcodes wavefront size 64
- `amd/emu/wavefront.go` allocates register storage for 64 lanes
- `amd/timing/cu/cubuilder.go` assumes 4 SIMDs per CU, 16384 VGPRs per SIMD, and 3200 SGPRs per CU
- `amd/timing/cu/scoreboard.go` hardcodes 256 VGPRs and 102 SGPRs
- `amd/timing/cp/internal/resource/*` assumes GCN/CDNA-style register and LDS accounting

Current ISA support gaps relevant to this workload:

- no RDNA3.5 architecture mode
- no wave32 execution model
- no VOPD decode or execution path
- no WMMA execution path for RDNA3.5
- `s_setprio` is decoded but not implemented in emulation
- `s_clause` and `s_delay_alu` are not implemented in emulation
- `buffer_gl0_inv` is not modeled
- the existing CDNA3 path is the wrong architectural bucket for `gfx1151`

The repo does have reusable pieces:

- HSACO V5 loading is already implemented in `amd/insts/hsaco.go`
- there is existing work for `gfx942` V5 code objects and hidden HIP args
- `v_perm_b32`, `s_setprio`, `ds_read_b128`, `ds_write_b128`, and some global instructions already appear in decode tables

## Phase 1: Functional RDNA3.5 Subset

### Objective

Run a real `gfx1151` HIP kernel correctly in emulation before attempting accurate timing.

### Scope boundary

The first subset should explicitly exclude:

- graphics shaders
- wave64 support
- texture/image ISA
- ray tracing ISA
- trap handling and TTMP behavior beyond what the target kernel needs
- full RDNA3.5 ISA coverage
- full cache-coherence semantics for invalidation instructions

The goal is not "support all RDNA3.5". The goal is "support the real emitted ISA of the target kernel family, starting from the simplest useful kernel and climbing toward the mixed-precision `scaled_mm` path".

### Preferred bring-up ladder

If the mixed-precision kernel is too complex to begin with, use a staged ladder so progress is visible early.

Recommended order:

1. Synthetic RDNA3.5 microkernels:
   - WMMA-only
   - LDS-only load/store
   - barrier-only
   - VOPD-only
2. FP16 full kernel from `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
3. Mixed-precision kernel from `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

Why the FP16 kernel is the best first full-kernel target:

- it still exercises the common RDNA3.5 mechanisms we need first:
  - wave32
  - `v_wmma_f32_16x16x16_f16`
  - `VOPD` / `v_dual_*`
  - `s_clause`
  - `s_delay_alu`
  - `s_setprio`
  - `s_barrier`
  - `buffer_gl0_inv`
  - `global_load_b128`
  - `global_store_b128`
  - `ds_load_b128`
  - `ds_store_b128`
  - `ds_store_b16_d16_hi`
- it removes the fp8 decode path and `v_perm_b32`, which are mixed-precision-specific complications
- it is a better first target for visible simulator progress and for early timing-model calibration

### Phase 1A: Create a real workload harness

Build a stable test target before changing the simulator.

Work items:

- Extract one representative `gfx1151` code object from the existing fatbin.
- Add a small standalone runner in MGPUSim that loads that external `.hsaco` and launches one kernel symbol directly.
- Create at least one reduced standalone HIP micro-kernel for each hard feature:
  - WMMA-only kernel
  - LDS transpose kernel
  - barrier/synchronization kernel
  - VOPD-only kernel
- Add one fixed-config full-kernel harness for the FP16 path in `hip_kernel_fp16.cu`.
- Add one fixed-config full-kernel harness for the mixed-precision path in `hip_kernel.cu`.
- Keep the first full-kernel config intentionally simple.

Recommended first full-kernel config:

- FP16 kernel first:
  - `ConfigTag<1, 1, 2, 1, 2>`
  - one wave per workgroup
  - `kEnableAWsgr == false`
  - `kEnableBPrefetch == false`
- Mixed-precision kernel second:
  - `ConfigTag<1, 1, 2, 1, 2>`
  - one wave per workgroup
  - `kEnableAWsgr == false`
  - one FP8 format first, then both formats

Why this is the best starting point:

- wave32 still gets exercised
- WMMA still gets exercised
- single-wave workgroups avoid multi-wave barrier correctness in the first step
- LDS is still used, but the workgroup-level synchronization path is simpler
- the FP16 path avoids mixed-precision-specific decode complexity while still exercising the common RDNA3.5 substrate

Exit criteria:

- the simulator can load a real extracted `gfx1151` `.hsaco`
- the FP16 full-kernel harness runs far enough to expose missing common RDNA3.5 ISA and architectural assumptions
- the mixed-precision harness is available as the next-stage target

### Phase 1B: Add an `RDNA35` architecture mode

Do not keep growing the current `IsCDNA3` boolean path. Add a real architecture target.

Work items:

- extend `amd/arch/arch.go` with `RDNA35`
- extend runner flags to accept `rdna35|gfx1151`
- introduce architecture-specific configuration for:
  - wavefront size
  - SIMD count per CU
  - CU per WGP and WGP count
  - SGPR/VGPR resource accounting
  - LDS capacity and WGP-vs-CU ownership
- route emulation and disassembly through architecture selection instead of `IsCDNA3`

Files likely affected:

- `amd/arch/arch.go`
- `amd/samples/runner/flag.go`
- `amd/samples/runner/emusystem/emugpu/builder.go`
- `amd/insts/*`

Exit criteria:

- the emulator can be launched in an explicit `rdna35` mode
- architecture-dependent assumptions are no longer hardcoded to `GCN3` or `CDNA3`

### Phase 1C: Make wave32 a first-class execution mode

Wave32 is the highest-impact architectural change for correctness.

Work items:

- change workgroup-to-wavefront formation to use architecture wave size instead of hardcoded 64
- update `InitExecMask` generation and handling for wave32
- update emulator register-file sizing and lane iteration logic
- update `EXEC` and `VCC` semantics so wave32 uses only low 32 bits while preserving 64-bit architectural state containers where needed
- update scoreboard and register addressing assumptions in timing-side code, even if timing is not yet accurate

Files likely affected:

- `amd/kernels/gridbuilder.go`
- `amd/kernels/grid.go`
- `amd/emu/wavefront.go`
- `amd/timing/wavefront/wavefront.go`
- `amd/timing/cu/registerfile.go`
- `amd/timing/cu/scoreboard.go`

Exit criteria:

- one-wave `gfx1151` kernels execute with correct lane count and correct per-lane results

### Phase 1D: Implement the minimum ISA subset for the real kernel

Split this into a FP16-first common subset and a mixed-precision add-on subset.

Correctness-critical instructions for the FP16-first common subset:

- `v_wmma_f32_16x16x16_f16`
- VOPD forms used by this kernel:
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

Mixed-precision add-on instructions after the FP16 kernel works:

- `v_perm_b32`
- `global_load_u16`

Functional no-ops for the first subset:

- `s_setprio`
- `s_clause`
- `s_delay_alu`
- `buffer_gl0_inv`

Recommended implementation strategy:

- Treat `s_clause`, `s_delay_alu`, `s_setprio`, and `buffer_gl0_inv` as no-ops in emulation first.
- Implement VOPD functionally by decoding both halves and executing them with RDNA3.5 read-before-write semantics.
- Implement WMMA as a software helper over the exact lane/fragments used by `v_wmma_f32_16x16x16_f16` wave32.
- Implement `ds_store_b16_d16_hi` explicitly instead of trying to fake it through existing DS paths.
- Use the FP16 full kernel as the first full-kernel correctness target.
- Add `v_perm_b32` and the mixed-precision-specific load path only after the FP16 full kernel is stable.

Files likely affected:

- `amd/insts/format.go`
- `amd/insts/decodetable.go`
- `amd/insts/disassembler.go`
- `amd/emu/` plus a new `amd/emu/rdna35/` package

Exit criteria:

- a fixed representative FP16 kernel specialization produces bitwise-correct output for small matrices
- after that, a fixed representative mixed-precision `scaled_mm` specialization produces bitwise-correct output for small matrices
- the mixed-precision runner then works for both FP8 input formats

### Phase 1E: Expand from single-wave to real workgroups

After the simplest single-wave FP16 config works, extend to the configs that actually stress workgroup behavior, first for FP16 and then for mixed precision.

Work items:

- validate multi-wave workgroups
- validate real `s_barrier` behavior
- validate LDS sharing across waves in a workgroup
- validate larger `block_warps_m` and `block_warps_n` combinations
- validate WSGr-enabled paths

Exit criteria:

- the representative FP16 config matrix runs correctly in emulation
- then the representative mixed-precision config matrix from `launch_scaled_mm` runs correctly in emulation

## Phase 2: Accurate Timing For This Real Machine

### Objective

Turn the functional subset into a timing model that predicts this machine's behavior for the target kernel family with useful accuracy.

### Guiding principle

Do not try to build a generic RDNA3.5 timing model first. Build a `gfx1151` timing model for the actual machine and calibrate it against real data from this machine.

### Phase 2A: Build a runnable but rough RDNA3.5 timing model

Before calibration, the timing model must at least reflect the right structure.

Required structural changes:

- add a `gfx1151` timing configuration under `amd/samples/runner/timingconfig/`
- model 40 CUs / 20 WGPs
- model 2 SIMD32 per CU and 4 SIMD32 per WGP
- make wave32 the default execution width
- change occupancy/resource accounting to RDNA3.5-style limits:
  - 16 waves per SIMD
  - 1536 VGPRs per SIMD
  - WGP-aware LDS accounting
  - 64 KB max LDS per workgroup, 128 KB physical LDS per WGP
- treat WGP as a real scheduling/resource domain, not just a renamed CU

Minimum timing support to add:

- instruction timing path for `v_wmma_f32_16x16x16_f16`
- VOPD issue/execute path
- `s_clause` and `s_delay_alu` front-end behavior
- LDS timing for `ds_load_b128`, `ds_store_b128`, `ds_store_b16_d16_hi`
- vector-memory timing for `global_load_b128`, `global_store_b128`, `global_load_u16`
- workgroup barrier timing
- basic `s_setprio` impact on scheduling

Exit criteria:

- timing simulation runs the representative kernel end-to-end without architectural panics
- occupancy and resource allocation look plausible for extracted code object metadata

### Phase 2B: Profile the real machine with targeted microbenchmarks

Use the machine as the source of truth.

Create dedicated microbenchmarks for:

- WMMA-only inner loop latency and throughput
- VOPD-only permute and unpack loop
- LDS load/store bandwidth and `ds_store_b16_d16_hi` behavior
- global-to-LDS staging bandwidth
- barrier cost with 1, 2, 4, 8 waves per workgroup
- `s_setprio` scheduling effect
- epilogue-only store path with scale and bias

These microbenchmarks should be compiled for `gfx1151` and kept separate from the full PyTorch extension so they are easy to run repeatedly.

Calibration order for real kernels:

1. synthetic microkernels
2. FP16 full kernel from `hip_kernel_fp16.cu`
3. mixed-precision kernel from `hip_kernel.cu`

Why this order is better:

- the FP16 kernel calibrates the common scheduler, fetch, WMMA, LDS, and VMEM mechanisms without the extra fp8 decode path
- the mixed-precision kernel can then be used specifically to identify the incremental cost of `v_perm_b32`, `global_load_u16`, and fp8 unpacking

### Phase 2C: Use real profiling tools in a fixed workflow

Use the profiling workflow already documented in `~/ComfyUI-FeatherOps/doc/GFX1151_REFERENCE.md`.

Recommended data sources:

- `rocprofv3 --kernel-trace --stats`
- PMC runs for counters already known to work on this machine:
  - `VALUInsts`
  - `L2CacheHit`
  - `LDSBankConflict`
- PC sampling for issue-side stall attribution
- thread tracing for per-wave overlap and barrier behavior

Use profiling in this order:

1. kernel trace and wall time
2. PMCs for coarse behavior
3. PC sampling for front-end stalls and hot instructions
4. thread trace for overlap, barriers, and queueing behavior

### Phase 2D: Calibrate one subsystem at a time

Calibrate in this order so the model converges faster:

1. Front-end and fetch
2. Scalar scheduling effects
3. VOPD issue rules
4. WMMA latency and throughput
5. LDS path and bank behavior
6. global-memory path and cache invalidation behavior
7. workgroup barriers and WGP residency

Concrete calibration targets:

- `s_clause` reduces wave interleaving during grouped VMEM/VALU sections
- `s_delay_alu` affects readiness timing instead of being a plain NOP
- `v_wmma_f32_16x16x16_f16` matches measured latency and throughput
- `v_dual_*` issue as legal wave32 dual-ops with the right restrictions
- LDS path reproduces measured transpose-loop behavior and bank-conflict trends
- global-memory staging matches observed bandwidth limits for this APU

### Phase 2E: Validate against the full kernel family

After microbenchmarks are calibrated, validate the full `scaled_mm` kernel family.

Validation matrix should vary:

- `block_warps_m`
- `block_warps_n`
- `unroll_k`
- `repeat_m`
- `repeat_n`
- FP8 format (`e4m3` and `e5m2`)
- with and without `scale`
- with and without `bias`

Use a small, medium, and large problem set for each.

Recommended acceptance target for timing:

- first milestone: trend-correct and within 30-40% for representative configs
- second milestone: average error below 20% on the selected validation matrix

### Phase 2F: Make The Timing Model Useful For Bottleneck Analysis

Matching total runtime is not enough. The timing model must explain why a kernel is slow in terms of component behavior that can be compared against real-machine experiments.

The model should therefore be built as a bottleneck-analysis model, not only as a throughput-fitting model.

#### Findings from the current timing code

The current timing model is not yet suitable for rigorous `gfx1151` bottleneck analysis. It has useful structure, but several key components are still too simplified.

Current limitations visible in the code:

- Wave issue is modeled as round-robin across SIMD pools with oldest-ready selection and a simple per-execution-unit mask. This is useful as a placeholder, but it is not yet a trustworthy RDNA3.5 wave-scheduler model.
- Instruction fetch is modeled as 64-byte aligned reads into a per-wave instruction buffer. There is no explicit instruction-cache hierarchy, no realistic fetch/decode bandwidth model, and no explicit handling of front-end pressure from 96-bit instructions.
- Decode is a one-cycle unit with a small queue. There is no predecode, clause-aware grouping, or realistic decoder resource model.
- SIMD execution latency is currently derived from a simple width formula. There is no real WMMA pipe model, no real VOPD issue model, and no realistic contention between decode, VALU, WMMA, and other issue classes.
- LDS timing is currently a fixed-latency block. It does not yet expose bank structure, queue depth, or realistic bandwidth/port limitations.
- Vector memory uses a simple coalescer plus a heuristic coalescing penalty. That is useful for a first-order model, but not for explaining real `gfx1151` refill bottlenecks.

Implication:

- The current model can support architectural intuition and controlled counterfactuals.
- It cannot yet be used as rigorous evidence for real `gfx1151` front-end, scheduler, or queue bottlenecks.

#### Requirements for a bottleneck-useful component model

Each component model should satisfy all of the following:

- It exposes explicit internal state, not just final runtime.
- It emits machine-readable blocked reasons.
- It is parameterized only by quantities that can be inferred or bounded from real experiments.
- It supports counterfactual changes such as increased fetch width, deeper queues, or different issue rules.
- It can be validated by differential experiments rather than only by a single runtime match.

Each component model should define:

- inputs
- state variables
- arbitration rules
- service rules
- blocked reasons
- externally visible summary metrics

#### Wave scheduler model requirements

The scheduler model must move beyond simple round-robin issue.

The `gfx1151` scheduler model should represent at least:

- wave residency per SIMD32 and per WGP
- ready vs blocked waves
- blocked reason categories:
  - fetch blocked
  - decode blocked
  - waitcnt blocked
  - LDS queue blocked
  - vector-memory queue blocked
  - barrier blocked
  - execution-unit unavailable
  - scoreboard/dependency blocked
- age or fairness state for each resident wave
- priority state affected by `s_setprio`
- clause-related grouping or reduced interleaving when `s_clause` is present

The scheduler model should expose tunable rules for:

- per-cycle issue width by instruction class
- fairness policy
- preference for oldest-ready vs rotating-ready
- how long a wave may keep front-end ownership under clause-like grouping
- whether issue is limited per SIMD, per CU, or per WGP for different instruction classes

The scheduler model should emit:

- selected wave per cycle or per issue event
- rejected candidate waves and the reason they were rejected
- ready-wave count over time
- active-wave count over time
- issue utilization by unit and instruction class

Real-machine experiments needed to identify scheduler behavior:

- occupancy sweep with identical code and varying VGPR/LDS footprint
- mixed ready-population kernels where some waves are compute-heavy and others are intentionally memory-stalled
- `s_setprio` microbenchmarks to test whether high-priority waves get measurably different progress
- clause/no-clause versions of the same assembly loop to measure whether clause grouping changes interleaving
- barrier fan-in kernels with 1, 2, 4, and 8 waves per workgroup

Validation targets for the scheduler model:

- throughput scaling with active waves
- exposed vs hidden memory latency as occupancy changes
- fairness of progress among resident waves
- barrier drain behavior
- sensitivity to `s_setprio` and clause structure

#### Instruction fetch and front-end model requirements

This is one of the highest-priority areas because the current optimization question is already strongly tied to fat instruction sequences such as `v_perm_b32` with inline literals.

The front-end model should explicitly represent:

- per-wave PC and instruction stream
- variable instruction sizes:
  - 32-bit
  - 64-bit
  - 96-bit
- instruction-cache line residency
- fetch bandwidth in bytes per cycle
- fetch queue and decode queue occupancy
- decode bandwidth and backpressure
- possible clause-aware fetch/decode grouping
- possible sharing of front-end resources across waves or SIMD32s

The front-end model should emit:

- instruction bytes fetched
- instruction-cache hit/miss counts
- fetch queue occupancy over time
- decode queue occupancy over time
- cycles blocked by fetch bandwidth
- cycles blocked by decode bandwidth
- top PCs blocked by front-end limitations

Real-machine experiments needed to identify fetch behavior:

- same semantics with different instruction encodings and different code size
- direct comparison of loops built from:
  - short instructions only
  - `v_perm_b32` with inline literals
  - equivalent forms with different literal placement or code size
- loop-body footprint sweep to test instruction-cache working-set limits
- alignment and padding sweep for identical loop semantics
- occupancy sweep for the same loop body to test front-end contention across waves
- VOPD density sweep to see whether packed dual-op loops change front-end pressure

Validation targets for the fetch model:

- slowdown from larger instruction encodings
- sensitivity to loop-body size and alignment
- sensitivity to resident wave count for fixed code
- stability of the model across problem sizes when code footprint is unchanged

#### Decode and issue model requirements

The decoder and issue model must become more than a one-cycle relay.

It should represent:

- separate front-end decode bandwidth from execution-unit issue bandwidth
- legality and restrictions for `VOPD`
- contention between SALU, VALU, WMMA, LDS, and VMEM issue paths
- effects of `s_delay_alu` on readiness timing and reissue timing

Real-machine experiments needed:

- same work with and without `VOPD` opportunities
- controlled SALU-heavy vs VALU-heavy vs mixed loops
- controlled insertion and removal of `s_delay_alu`
- issue-limited kernels with no memory traffic

Validation targets:

- issue rate by class
- VOPD packing benefit
- sensitivity to inserted delay instructions

#### WMMA and execution-pipe model requirements

The WMMA model must match not only average latency but also overlap behavior with other issue classes.

It should represent:

- WMMA latency and initiation interval
- interaction with VALU and VOPD issue
- register and result readiness timing visible to the scheduler

Real-machine experiments needed:

- WMMA-only dependency chains for latency
- independent WMMA streams for throughput
- WMMA mixed with `v_perm_b32` or `v_dual_*` for overlap and interference

Validation targets:

- measured latency
- measured throughput
- exposed WMMA share under mixed loops

#### LDS subsystem model requirements

The LDS model must become queue- and bandwidth-aware.

It should represent:

- WGP-scoped LDS capacity
- LDS queue depth
- service bandwidth in bytes per cycle
- per-operation cost for:
  - `ds_load_b128`
  - `ds_store_b128`
  - `ds_store_b16_d16_hi`
- bank behavior and bank-conflict penalties when measurable
- barrier interaction and drain behavior

Real-machine experiments needed:

- pure LDS load loops
- pure LDS store loops
- mixed load/store transpose loops
- `ds_store_b16_d16_hi` focused loops
- occupancy sweep at fixed LDS traffic

Validation targets:

- throughput of LDS-only kernels
- sensitivity to workgroup size and wave count
- consistency with `LDSBankConflict` PMC trends

#### Vector-memory and cache model requirements

The vector-memory model must explain refill behavior, not just approximate it.

It should represent:

- VMEM request generation and coalescing
- queue depth and service bandwidth
- cache-line granularity and alignment effects
- L2 hit/miss sensitivity where measurable
- semantics of invalidation-like instructions such as `buffer_gl0_inv`
- how `s_waitcnt vmcnt` exposes or hides refill latency

Real-machine experiments needed:

- global-load-only kernels with matching code but different coalescing quality
- cacheline alignment sweep
- problem-size sweep across cache-fit and non-cache-fit regions
- refill vs compute ablation kernels like the ones already in `tmp_mixed_precision_analysis/`

Validation targets:

- refill cost under controlled coalescing
- cache-sensitivity trends
- exposed `vmcnt` stalls as occupancy changes

#### Waitcnt and barrier model requirements

These are control mechanisms, but they are critical for bottleneck explanation.

The model should explicitly track:

- outstanding VMEM count
- outstanding LGKM/LDS count
- wakeup condition for `s_waitcnt`
- barrier arrival count and release behavior
- whether waves are blocked by memory completion or by synchronization policy

Real-machine experiments needed:

- memory completion chains with inserted `s_waitcnt`
- workgroup barrier loops with controlled wave count
- barrier placement sensitivity in otherwise identical kernels

Validation targets:

- exposed synchronization cost
- wakeup timing trends
- barrier scaling with workgroup size

#### Minimum real-machine experiment suite for model development

Because PC sampling and ATT are not sufficient on their own, model development should rely heavily on differential microbenchmarks and ablation math.

Required experiment classes:

- occupancy sweep experiments
- instruction-size sweep experiments
- loop-footprint sweep experiments
- WMMA-only latency and throughput experiments
- VOPD-only issue experiments
- LDS queue/bandwidth experiments
- VMEM refill and waitcnt experiments
- clause and priority experiments
- barrier scaling experiments

Preferred evidence style:

- compare two kernels that differ in exactly one modeled mechanism
- fit the minimum model change that explains the delta
- reject models that only fit total runtime without matching the delta trend

## AI Harness Implementation

The AI harness should not be a free-form log parser. It should be a structured experiment and analysis system that can compare hardware and simulator evidence in the same schema.

### Design goals

The harness should let AI answer questions of the form:

- what is the dominant blocked reason for this kernel configuration
- how much headroom would be recovered if one component improved
- which hypothesis best explains the observed differential measurement
- what experiment should be run next to reduce uncertainty

### Core principle

The AI should never rely on prose-only interpretations. It should consume structured outputs from both the simulator and the real machine.

### Simulator-side implementation

Add a structured tracing layer for the timing model.

Recommended instrumentation points:

- `amd/timing/cu/scheduler.go`
- `amd/timing/cu/fetcharbiter.go`
- `amd/timing/cu/decodeunit.go`
- `amd/timing/cu/issuearbiter.go`
- `amd/timing/cu/simdunit.go`
- `amd/timing/cu/ldsunit.go`
- `amd/timing/cu/scalarunit.go`
- `amd/timing/cu/vectormemoryunit.go`
- `amd/timing/cu/computeunit.go`

Recommended outputs for each run:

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

Required fields in `kernel_summary.json`:

- model version hash
- kernel symbol
- launch shape
- workgroup shape
- code object metadata:
  - SGPR count
  - VGPR count
  - AGPR count if modeled
  - LDS size
  - wavefront size
- total cycles
- total instructions
- issue utilization by class
- average active waves per SIMD
- average ready waves per SIMD
- blocked-cycle breakdown by reason

Required fields in `wave_states.jsonl`:

- cycle or time-window index
- wave ID
- WGP ID
- CU ID
- SIMD ID
- PC
- state
- blocked reason
- outstanding VMEM count
- outstanding LGKM count
- priority state
- clause state if modeled

Required fields in `issue_events.jsonl`:

- cycle
- wave ID
- SIMD ID
- PC
- instruction text
- instruction class
- issue accepted or rejected
- rejection reason if rejected

Required fields in `fetch_events.jsonl`:

- cycle
- wave ID
- PC
- requested address
- bytes requested
- fetch-queue occupancy
- decode-queue occupancy
- cache hit or miss if modeled
- blocked reason if no fetch was issued

Required fields in `mem_events.jsonl`:

- cycle
- wave ID
- PC
- memory class:
  - LDS
  - VMEM
  - scalar memory
- request size
- queue occupancy
- completion cycle
- waitcnt-visible completion

### Hardware-side ingestion

Add importers that normalize real-machine data into the same analysis schema.

Data sources to ingest:

- benchmark result CSV/TXT files
- `rocprofv3 --kernel-trace --stats` output
- PMC CSV or SQLite output
- ATT occupancy and wave-state JSON files when useful
- existing ablation outputs already stored under `tmp_mixed_precision_analysis/`

Recommended normalized hardware outputs:

- `hardware_manifest.json`
- `hardware_kernel_summary.json`
- `hardware_counter_summary.json`
- `hardware_ablation_summary.json`

Important note:

- PC sampling and ATT should be treated as supporting evidence only.
- The primary calibration evidence should be runtime deltas, occupancy math, kernel-trace timing, and controlled ablations.

### Harness CLI and workflow

Implement the AI harness as a small tool layer rather than embedding analysis logic inside the simulator core.

Recommended layout:

- `tools/aiharness/README.md`
- `tools/aiharness/schema/`
- `tools/aiharness/run_sim.py`
- `tools/aiharness/ingest_rocprof.py`
- `tools/aiharness/ingest_att.py`
- `tools/aiharness/compare.py`
- `tools/aiharness/report.py`

Recommended commands:

- run simulator on one experiment config
- ingest one hardware experiment directory
- compare simulator and hardware summaries
- generate a bottleneck report
- run a counterfactual sweep over one model parameter or component knob

### AI-facing analysis contract

The AI harness should expose a stable contract to the model.

For each experiment, the AI should receive:

- one normalized config record
- one normalized hardware summary
- one normalized simulator summary
- one differential report
- one uncertainty report

The differential report should answer:

- which quantities match
- which quantities disagree
- which component hypotheses are consistent with the disagreement
- which next experiment would best discriminate between those hypotheses

### Counterfactual support

The simulator is most valuable when used for controlled what-if analysis.

The harness should support toggles such as:

- increased fetch bandwidth
- increased decode bandwidth
- different wave issue rules
- deeper LDS queue
- deeper VMEM queue
- reduced WMMA latency
- reduced `v_perm_b32` issue or fetch cost

The output should include estimated headroom recovery for each toggle.

### Guardrails for AI conclusions

The AI should only make strong bottleneck claims when at least one of the following is true:

- the claim is supported by a real-machine differential experiment
- the claim is supported by a simulator counterfactual that also matches the measured differential trend
- the claim is bounded by occupancy math or instruction-count math

The harness should therefore attach confidence labels:

- measured
- inferred from differential experiment
- simulator-supported hypothesis
- weak hypothesis

### Acceptance criteria for the AI harness

The harness is good enough when AI can produce a report that:

- identifies the top blocked reasons for a kernel config
- quantifies likely headroom from each major subsystem
- explains disagreement between simulator and hardware in machine-readable terms
- recommends the next discriminating experiment rather than only the next optimization guess

## Recommended Milestones

### M1: External `gfx1151` kernel harness

- load extracted `gfx1151` `.hsaco`
- launch one fixed kernel specialization

### M2: RDNA3.5 wave32 emulation skeleton

- `rdna35` architecture mode exists
- wave32 grid splitting and register files work

### M3: Simplest kernel specialization runs correctly

- synthetic RDNA3.5 microkernels run correctly

### M4: FP16 full kernel runs correctly

- one-wave workgroup
- no WSGr
- no B prefetch at first

### M5: Full functional subset for mixed-precision `scaled_mm`

- multi-wave workgroups
- WSGr variants
- both FP8 formats

### M6: Rough timing model runs

- real `gfx1151` structure modeled
- representative FP16 kernel runs in timing mode first
- representative mixed-precision kernel runs in timing mode second

### M7: Calibrated timing model

- calibrated against microbenchmarks and real kernel runs on this machine
- FP16 path calibrated before mixed-precision-specific front-end modeling

## Risks And Design Notes

- The compiler-generated ISA is broader than the source-level builtin list. The simulator must follow the generated code, not the source alone.
- `VOPD` is mandatory for this workload because the compiler emits `v_dual_*` heavily.
- `s_clause` and `s_delay_alu` matter for timing even if they can be no-ops for functional emulation.
- `buffer_gl0_inv` may be a functional no-op at first, but it should become a timing event later.
- The FP16 kernel is the best first full-kernel target because its built `gfx1151` code object still exercises the common RDNA3.5 substrate while omitting the mixed-precision-specific `v_perm_b32` decode path.
- The code object exposes `.num_agpr` symbols. Functional subset work may be able to ignore AGPR resource pressure, but timing work should not.
- RDNA3.5 LDS is WGP-scoped. Reusing the current per-CU LDS model unchanged will give the wrong occupancy and barrier behavior.
- The current repo's partial `gfx942` path is useful for V5 HSACO loading and some decode infrastructure, but `gfx1151` should not be implemented as "more CDNA3".

## Recommended First Implementation Order

1. Add `rdna35|gfx1151` architecture selection.
2. Make wave size configurable and get wave32 working everywhere.
3. Build the extracted-kernel harness and simplest synthetic plus FP16 fixed config.
4. Implement functional no-ops for `s_clause`, `s_delay_alu`, `s_setprio`, and `buffer_gl0_inv`.
5. Implement `VOPD` for the specific `v_dual_*` ops emitted by the FP16 kernel.
6. Implement `v_wmma_f32_16x16x16_f16` wave32.
7. Implement the FP16 DS/global variants used by the kernel.
8. Get the FP16 full kernel working before adding mixed-precision-specific `v_perm_b32` and `global_load_u16` support.
9. Expand to multi-wave workgroups and WSGr paths.
10. Add a rough `gfx1151` timing model and calibrate it on synthetic plus FP16 kernels first.
11. Extend calibration to the mixed-precision kernel and its front-end-specific bottlenecks.
