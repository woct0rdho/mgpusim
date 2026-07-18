# gfx1151 Timing Infrastructure Design

## Status

Implemented. This document records the timing-infrastructure refactor completed before concrete gfx1151 kernel calibration.

The refactor migrates the timing behavior that already existed on the branch. It does not claim that the migrated values are accurate gfx1151 hardware measurements, and it does not refresh any historical timing result.

## Purpose

The timing CU previously mixed several kinds of configuration and policy:

- Akita component geometry in `cu.Spec`
- hardcoded latency and capacity constants in CU subunits
- platform-builder methods that changed individual CU timing fields
- wave32 checks used as a proxy for gfx1151
- duplicated scoreboard flags and two SIMD execution paths
- provisional probe-derived rules embedded directly in mechanism code

That layout made a calibration run difficult to reproduce and made it easy for a wave32 target to inherit gfx1151 behavior accidentally. The implemented design gives each timing CU one architecture-selected, serializable timing profile while preserving the existing mechanisms as the pre-calibration baseline.

## Scope and Calibration Boundary

This change covers timing-model infrastructure only:

- immutable component configuration
- architecture profile selection
- platform override propagation
- typed per-wave dependency state
- removal of superseded code paths
- diagnostic recording of the active profile

It deliberately does not:

- fit any new latency to hardware
- claim precise cycle accuracy for a kernel
- refresh old benchmark numbers
- complete checkpointing of pointer-rich CU middleware state
- replace provisional load-use or load/WMMA rules with an asserted microarchitectural model

The current numbers remain provisional inputs to mechanisms. Future calibration must change profile values or replace a provisional mechanism only when direct hardware evidence supports the change.

## Configuration Model

### CU component specification

`amd/timing/cu/timingconfig.go` defines `TimingSpec` with these sections:

- `FrontendTimingSpec`
- `SchedulerTimingSpec`
- `BranchTimingSpec`
- `ScoreboardTimingSpec`
- `VALUTimingSpec`
- `LDSTimingSpec`
- `ScalarMemoryTimingSpec`
- `VectorMemoryTimingSpec`

`cu.Spec` contains one `Timing TimingSpec` value. Once the CU component is built, that value is part of the component's immutable specification. CU subunits read the profile from `cu.comp.Spec()` rather than keeping independently configurable copies.

`TimingSpecForArchitecture` returns a fresh value for GCN3, CDNA3, or RDNA 3.5. `SpecForArchitecture` combines that timing profile with the architecture's CU geometry, register capacity, wave size, LDS capacity, and allocation rules.

### Akita v5 checkpoint representation

Akita v5's default specification validator rejects nested structs unless the top-level specification provides explicit JSON serialization. Flattening every timing field into `cu.Spec` would make the component checkpoint-compatible, but would discard the sectioned profile abstraction.

`cu.Spec` therefore implements `json.Marshaler` and `json.Unmarshaler`. The custom representation serializes the complete component specification, including the nested timing profile. This uses Akita's supported custom-spec serialization path and keeps the profile both structured and checkpoint-compatible.

The existing CU runtime-state limitation remains: wavefront pools, pipelines, scoreboards, and in-flight memory records still live in middleware and are not yet pure serializable `cu.State` data.

### Profile validation

The CU builder validates positive capacities required for construction, including front-end buffers, SIMD capacity, register-array dimensions, LDS bank geometry, scalar-memory buffers, and VMEM pipeline and request widths. Disabled feature-specific latencies may remain zero.

## Architecture Profiles

### Common migrated baseline

The common profile preserves values that were previously unconditional or represented by CU builder defaults:

| Area | Migrated baseline |
|---|---|
| Front end | 256-byte instruction buffer, fetch width 4, decode buffer 4 |
| Scheduler | barrier buffer 16, stop after 4 no-progress cycles, `s_waitcnt_depctr` VA_VDST delay 3, vector `s_delay_alu` dependency delay 5 |
| Scoreboard latencies | default VALU 4, integer add 5, FP64 8, VOPD 2, WMMA 32, scalar 2, branch 3 |
| VALU | 16 single-precision units, pipeline capacity 1, WMMA execution latency 32, five post-depctr consumer adjustments |
| LDS | 64 banks, 4-byte bank words, maximum modeled conflict latency 64 |
| Scalar memory | read buffer 16, request issue width 4 |
| VMEM | instruction pipeline 6 stages, transaction pipeline 10 stages wide 1, four post-instruction entries per SIMD, post-transaction buffer 8, 512 in-flight transactions, request width 16, response width 16 |
| VMEM penalties | underutilization 4, global load B128 2, global store B128 2, global load U16 1, other global VMEM 1 |

Scoreboard register arrays are sized from the selected architecture configuration rather than fixed package-level array lengths.

### RDNA 3.5 migrated behavior

The RDNA 3.5 profile explicitly enables behavior that was previously selected by wave32 checks, architecture checks, or the Radeon platform builder:

- register scoreboarding
- fast branch writeback
- the outstanding-load self-dependent integer-add adjustment
- same-SIMD WMMA/load peer latency of 112
- four VMEM instruction-pipeline stages
- global-load-B128 coalescing penalty of 12
- global-load-B128 result-ready latency of 11
- asynchronous global-load-B128 completion delay of 179
- hot-reload latencies of 8 and 3, with a 16-instruction recent-reload window
- global-load-B128 peer and overload adjustments of 48, 16, 16, 8, and 192
- sparse-pair bonuses of 32 and 13
- a 16-instruction peer-load lookahead

These values describe the migrated branch behavior. They are not a completed gfx1151 calibration.

### CDNA3 and MI300X

The generic CDNA3 architecture profile does not enable gfx1151 hot-reload, peer-load, branch, or outstanding-load rules.

The MI300X platform applies its existing platform-specific override as one complete timing profile:

- scoreboarding enabled
- VMEM instruction pipeline 2 stages
- VMEM transaction pipeline 4 stages wide 8
- post-transaction buffer 64
- underutilization penalty 3

Keeping this as an explicit platform override preserves current MI300X behavior without adding gfx1151 feature flags to CDNA3.

### GCN3

GCN3 uses the common migrated pipeline and latency values with scoreboarding and gfx1151-only feature switches disabled. This preserves the legacy non-scoreboard execution behavior through the unified capacity-one SIMD pipeline.

## Platform Propagation

The configuration path is now:

1. `TimingSpecForArchitecture` constructs an architecture timing profile.
2. A platform builder optionally changes a copy of the full profile.
3. `shaderarray.Builder.WithCUTimingSpec` accepts the complete value.
4. `shaderarray.Builder.cuSpec` combines it with architecture geometry and platform frequency/cache-line configuration.
5. `cu.Builder.WithSpec` builds the component and all subunits from that immutable specification.

The Radeon builder no longer decides scoreboarding through a separate `shouldEnableRegisterScoreboard` helper. Selecting `arch.RDNA35` selects the RDNA 3.5 timing profile directly.

The shader-array builder no longer exposes individual methods for CU scoreboard, scalar-buffer, VMEM-stage, VMEM-width, or CU-local memory-buffer timing. Cache and interconnect controls remain separate because they configure shader-array components outside the CU.

## Mechanism Changes

### Front end and scheduler

Fetch width, instruction-buffer capacity, decode-buffer capacity, barrier-buffer capacity, no-progress shutdown, `s_waitcnt_depctr`, and `s_delay_alu` delays now come from the profile.

The issue arbiter reads the typed wavefront scoreboard directly. The duplicate CU-level helper for testing whether all wavefront pools were empty was removed.

### Scoreboard ownership

`Scoreboard` moved from `amd/timing/cu` to `amd/timing/wavefront` because it is per-wave runtime state. `Wavefront.Scoreboard` is now `*wavefront.Scoreboard` rather than `interface{}`.

The scoreboard owns dynamically sized slices for:

- VALU destination VGPR readiness
- post-VMEM VGPR result readiness
- outstanding asynchronous-load dependencies
- SGPR readiness
- SCC, VCC, and EXEC readiness

Dispatch creates a scoreboard only when the active profile enables it. Scheduler and VMEM code no longer perform type assertions against an untyped field.

### SIMD and VALU

The old split between a single `toExec` path and a scoreboard-enabled pipeline path was removed. Every architecture now uses one pipeline-slot implementation. A capacity of one preserves the previous non-scoreboard occupancy behavior while avoiding duplicated accept, run, flush, and tracing logic.

VALU execution width, pipeline capacity, WMMA latency, scoreboard latencies, WMMA/load interaction, and the existing load-use adjustments are profile inputs. WMMA execution still scales by the number of 32-lane groups because that is an execution-width calculation, not architecture selection.

### Branch, LDS, and scalar memory

Branch fast writeback is an explicit profile capability rather than a wave-size condition.

LDS bank count, bank word size, and latency clamp are profile values. LDS timing dispatch uses decoded instruction names rather than a legacy opcode-to-name fallback table.

Scalar-memory read-buffer capacity and request issue width are profile values.

### Vector memory

VMEM pipeline stages, widths, buffers, in-flight limits, request/response processing widths, coalescing penalties, result-ready delay, asynchronous completion, hot reload, peer-load interaction, overload behavior, sparse bonuses, and lookahead are all read from `VectorMemoryTimingSpec`.

The cache-line size used for utilization penalties comes from the CU component specification instead of a duplicated 64-byte constant.

Global VMEM timing classification now requires decoded instruction names. Numeric opcode fallbacks were removed so architecture-specific opcode collisions cannot silently select a timing rule.

## Reproducibility Diagnostics

When metric reporting is enabled, the runner creates an `mgpusim_cu_timing_specs` data-recording table. It records, for every timing CU:

- component location
- architecture name
- the complete active `TimingSpec` as deterministic JSON

This places the actual profile beside timing metrics in the run database. `run_timing_probe.sh` also exports the unique architecture/profile rows and CU counts to a `.timing-spec.tsv` summary. Platform overrides are therefore visible in the artifacts used for later analysis rather than being inferred from builder source or command-line context.

## Removed Infrastructure

The refactor removes superseded or unused paths rather than maintaining compatibility aliases:

- the old CU-local fixed-array scoreboard implementation
- the untyped `Wavefront.Scoreboard` field
- duplicated scoreboard-enable flags in dispatcher, scheduler, issue arbiter, and SIMD
- the non-pipelined SIMD execution path
- the CU builder's separate architecture override and individual shader-array CU-timing knob methods
- the unused `WfDispatchEvent` type
- the unused issue-arbiter all-pools-empty helper on `ComputeUnit`
- unused vector-memory completion bookkeeping fields and helpers
- wave32-as-gfx1151 timing checks
- timing opcode fallback maps for LDS and global VMEM classification
- the dormant detailed-HBM path in the Radeon builder and its inactive configuration fields

No v4 component, message, event, or pointer-identity behavior was reintroduced.

## Validation

The implementation is covered by:

- CU profile and JSON round-trip tests
- architecture-feature separation tests
- architecture-sized scoreboard tests
- shader-array profile propagation and override tests
- MI300X override tests
- migrated branch, scheduler, scoreboard, SIMD, LDS, VMEM, and wavefront-state tests
- repository-wide `go build ./...`
- repository-wide `go test ./...`
- repository-wide Ginkgo with the NVIDIA package skipped
- `golangci-lint run ./amd/... --timeout=10m` with zero issues
- anchored Feather MM FP16 and scaled-MM hardware-oracle checks
- matching hardware and functional-emulator checks for all five current gfx1151 microkernels
- a timing FIR run with `--report-all`
- the three-case MM FP16 timing diagnostic run, including verification that all 20 logical RDNA 3.5 CUs recorded the active profile

## Remaining Calibration Work

This infrastructure establishes where timing policy lives and how it is reproduced. It does not establish whether the current mechanisms are causal or whether their values match gfx1151.

Calibration should proceed one mechanism at a time:

1. establish placement and residency behavior
2. calibrate front-end and scheduler observations
3. calibrate isolated WMMA issue and dependency behavior
4. calibrate VMEM completion and load-use behavior
5. calibrate load/WMMA overlap and overload effects
6. validate the combined model on representative Feather FP16 matrix-multiplication tiles

Rules such as the outstanding-load dependent-add schedule and peer-load penalties must remain explicitly provisional until focused hardware evidence supports a microarchitectural explanation or a better mechanism replaces them.
