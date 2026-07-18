# gfx1151 / RDNA 3.5 Emulator Plan

## Goal

Develop a gfx1151 emulator that can reproduce both architectural behavior and the low-level hardware properties that determine kernel performance.

The long-term purpose is not only to predict total runtime. The emulator should expose and explain mechanisms that are difficult or impossible to observe reliably with tools such as `rocprofv3`, including:

- wave32 placement and residency within a WGP
- scheduler selection, ready-wave population, and wave-lifetime effects
- instruction fetch, decode, prefetch, and clause behavior
- dependency and scoreboard delays
- WMMA and VOPD issue behavior
- VMEM completion, load-use delay, and overlap with compute
- LDS sharing, bandwidth, bank conflicts, and barriers
- the interaction of these mechanisms under high-occupancy, high-workload kernels

Once calibrated, the emulator should be usable to guide real GPU kernel optimization when small changes in scheduling, resource allocation, instruction ordering, or memory overlap materially affect performance.

## Development Strategy

The work proceeds in increasing levels of complexity.

### Phase 1: Focused microkernels

Use small kernels that isolate one hardware property at a time. Each probe must first be functionally correct on both hardware and the emulator. Hardware measurements then become calibration targets for the timing model.

Current microkernel plans, ordered from the fewest timing-model assumptions to the most dependent combined behavior:

- [Wave placement](placement-probe.md): establish WGP residency, SIMD allocation, and stable placement before interpreting peer-wave effects.
- [WMMA dual-wave scheduling](wmma-dualwave-scheduler.md): isolate compute-pipeline latency, throughput, and scheduler competition without VMEM or LDS traffic.
- [Load-use delay](load-use-delay-probe.md): add VMEM completion, scoreboard readiness, wait instructions, and dependent versus independent consumers.
- [Load and WMMA dual-wave scheduling](load-wmma-dualwave-scheduler.md): combine the placement, WMMA, and load-use assumptions to study VMEM/compute overlap.
- [Overload latch](overload-latch-probe.md): add phase transitions, wave retirement, queue lifetime, and persistent backpressure on top of the combined load/WMMA model.

Profiler limitations and trustworthy measurements for the load/WMMA work are tracked in [profiler-tooling-issues.md](profiler-tooling-issues.md).

### Phase 2: FP16 matrix multiplication milestone

Use the Feather `mm_fp16` kernel family as the first realistic milestone. The emulator must:

- Decode every compiled specialization used by the test matrix.
- Match raw gfx1151 hardware output bit-for-bit.
- Reproduce the important occupancy, scheduling, fetch, LDS, VMEM, and WMMA behavior seen in representative tiles.
- Explain optimization-relevant trends, not merely fit one total-runtime number.

Large production GEMMs, such as high-workload square matrices, should be studied through representative tiles and focused stress cases before attempting routine full-size cycle-accurate simulation.

### Phase 3: More complicated kernels

After the FP16 milestone, generalize the model and validation method to kernels with additional data types, control flow, memory patterns, and scheduling interactions. The current Feather `scaled_mm` family is the first mixed-precision extension, but it is not the final scope of gfx1151 support.

New instructions and timing mechanisms should be added from evidence supplied by the next target workload rather than by silently falling back to legacy GCN behavior.

## Target Platform

- GPU: Radeon 8060S, gfx1151 / RDNA 3.5
- Wave size: 32 lanes
- Hardware organization used by the model:
  - 40 physical CUs
  - 20 WGPs
  - 4 SIMD32 units per WGP
  - 16 resident wave slots per SIMD
  - 49,152 VGPR lane-dwords per SIMD
  - 6,784 SGPR words per logical WGP
  - 128 KiB LDS per WGP
  - 64 KiB maximum LDS allocation per workgroup
- Primary FP16 milestone source:
  - `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Initial mixed-precision extension:
  - `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

Hardware behavior measured on this machine is the source of truth when documentation, compiler descriptions, profiler output, and observed execution disagree.

## Overall Progress

### Architecture and functional emulation

- Added gfx1151 / RDNA 3.5 architecture selection and wave32 launch support.
- Preserved the architecture-specific ALU split and implemented gfx1151 behavior in `amd/emu/gcn3`.
- Added semantic instruction dispatch so RDNA and legacy opcode-number collisions do not silently select the wrong GCN operation.
- Added the FP16, packed, VOPD, WMMA, scalar, LDS, FLAT, and scratch behavior required by the current Feather and probe kernels.
- Propagated launch wave size through the functional command processor so gfx1151 workgroups are formed from wave32 wavefronts.
- Made unsupported scratch-relevant instructions fail explicitly instead of silently under-allocating scratch.
- Confirmed that all 112 current `mm_fp16_kernel` symbols and all 224 current `scaled_mm_kernel` symbols decode.

### Functional correctness

- Completed raw-hardware comparison for the FP16 matrix multiplication milestone:
  - 28 autotune configurations
  - 4 template-boolean specializations
  - all 112 compiled symbols
  - checker inputs with and without bias
  - 224 bit-for-bit hardware comparisons
- Completed raw-hardware comparison for the mixed-precision extension:
  - 28 autotune configurations
  - 8 template specializations
  - all 224 compiled symbols
  - E4M3 and E5M2 inputs
  - BF16 and FP16 outputs
  - no-scale/no-bias and scale+bias modes
  - 448 bit-for-bit hardware comparisons
- Completed functional hardware and emulator checks for every current microkernel. See the individual microkernel plans for the exercised parameter matrices.

Functional correctness is now the regression baseline. Timing changes must not weaken it.

### WGP and occupancy model

- Represented gfx1151 timing CUs as logical WGPs with four SIMD32 units.
- Added architecture-aware SIMD allocation order.
- Added RDNA 3.5 SGPR, VGPR, LDS, barrier, and workgroup residency rules.
- Modeled the single-wave barrier bypass and the 64 KiB per-workgroup LDS limit.
- Exposed architecture and allocation properties through dispatcher/resource views.

### Timing-model foundation

- Added architecture-selected, immutable CU timing profiles for GCN3, CDNA3, and RDNA 3.5.
- Moved front-end, scheduler, branch, scoreboard, VALU, LDS, scalar-memory, and VMEM timing policy into serializable `cu.Spec` configuration.
- Replaced wave32-as-gfx1151 timing selection with explicit profile capabilities.
- Added architecture-sized per-wave scoreboards and a single SIMD pipeline path.
- Added timing behavior for clauses, `s_delay_alu`, `s_setprio`, `s_waitcnt_depctr`, and branch writeback.
- Added VMEM result-ready latency, asynchronous load completion, and grouped-transaction penalties.
- Added LDS bank-conflict timing.
- Added initial WMMA, load-use, and load/WMMA peer penalties.
- Added wavefront-state, front-end, scheduler-population, and active-timing-profile diagnostics.
- Added a stable SQLite metric filename path and timing-probe summaries.
- Removed obsolete timing flags, event paths, opcode fallbacks, and dormant builder configuration.

The completed infrastructure and its calibration boundary are described in [timing-infrastructure.md](timing-infrastructure.md). These mechanisms provide a calibration framework, but they do not yet establish precise cycle accuracy. Precise timing calibration is intentionally deferred until it is resumed as a separate task.

### Known functional limitations

- Functional `s_getreg_b32` does not currently model architectural cycle counters or physical HW-ID registers.
- Load-use functional tests therefore verify checksums and arithmetic sinks, not non-zero cycle values.
- Placement functional tests verify output, snapshot metadata, wave roles, and ID stability. Actual `HW_ID1` and `HW_ID2` values are zero in the functional emulator and are not compared with physical hardware placement IDs.
- These are known model gaps, not unverified computational output paths.

## Testing

Run commands from the repository root.

### Build and unit tests

```bash
go install go.uber.org/mock/mockgen@v0.6.0
go generate ./...
go build ./...
go test ./amd/insts ./amd/emu/gcn3 \
  ./amd/samples/runner/emusystem/emugpu \
  ./amd/tests/deterministic/gfx1151/...
ginkgo -r --skip-package=nvidia
golangci-lint run ./amd/... --timeout=10m
```

Generated mocks are intentionally ignored by Git. Regenerate them with `go generate ./...`, then run the repository-wide tests and lint directly.

### Feather correctness gate

Fast representative checks:

```bash
./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored
```

Full hardware-oracle matrices:

```bash
./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 full
./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm full
```

`run_matrix.sh` builds a hardware oracle, launches the exact compiled Feather specialization on the Radeon 8060S, saves its raw output, and requires the functional emulator to match that output. The local CPU-reference `-verify` path remains useful for development, but it is not a substitute for the hardware matrix.

### Microkernel correctness

Each microkernel plan contains its hardware build command, a small hardware correctness run, and the matching functional-emulator run. Run the relevant microkernel matrix whenever its instructions, launch path, arithmetic, memory behavior, or verification code changes.

### Timing diagnostics

The existing timing baseline runner remains available for future calibration work:

```bash
./amd/tests/deterministic/gfx1151/run_timing_probe.sh mm_fp16 /tmp/gfx1151-mm-fp16-probe
./amd/tests/deterministic/gfx1151/run_timing_probe.sh scaled_mm /tmp/gfx1151-scaled-mm-probe
```

It records raw SQLite metrics plus wavefront, front-end, scheduler, active timing-profile, and launch summaries. These runs are diagnostic only until precise timing work resumes.

## Roadmap

- Preserve the functional baseline. Keep all Feather hardware matrices and all microkernel correctness matrices passing as the instruction and timing models evolve.
- Resume microkernel timing calibration. Follow the dependency order above: placement and residency, isolated WMMA, load-use and VMEM readiness, combined load/WMMA overlap, then overload-latch and wave-lifetime/backpressure behavior.
- Complete the FP16 matrix multiplication milestone. Require representative `mm_fp16` tiles to match hardware trends for occupancy, blocked reasons, overlap, and runtime across more than one launch shape.
- Validate optimization decisions. Use the model to predict the direction and approximate magnitude of real kernel changes, then confirm those predictions on hardware.
- Generalize beyond the milestone. Extend the same evidence-driven process to `scaled_mm` and then to more complicated gfx1151 kernels with different data types, memory systems, and scheduling behavior.

## References

When architectural behavior is uncertain, consult:

- `~/rdna35-isa-markdown/`
- `~/amd-llvm-project/`
- emitted gfx1151 ISA from the compiler on this machine
- direct hardware output and targeted hardware probes

Prefer focused reproducers and explicit decode failures over speculative instruction semantics or silent legacy fallthrough.
