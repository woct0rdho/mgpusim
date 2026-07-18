# GFX1151 / RDNA3.5 Support Plan

## Objective

- Milestone reached: make the Feather timing path verify on `gfx1151` / RDNA3.5.
- Current phase: simplify the bring-up changes before deeper timing calibration work.
- Keep support scoped to the instructions and resources the Feather kernels actually use.

## Scope

- GPU target: Radeon 8060S
- Execution mode: wave32
- FP16 kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Mixed-precision kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Active Gates

- FP16 timing test: `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -timing -gpu gfx1151 -arch rdna35 -verify -disable-rtm -kernel-config 1,1,2,1,2,false,false -m 16 -n 32 -k 32 -input-pattern checker`
- FP16 timing bias test: same FP16 command with `-bias`
- Mixed-precision timing test: `go run ./amd/tests/deterministic/scaled_mm_gfx1151 -timing -gpu gfx1151 -arch rdna35 -verify -disable-rtm -kernel-config 1,1,2,1,2,false,false -m 16 -n 32 -k 32`
- Timing ISA trace for the FP16 test: same FP16 command with `-debug-isa`

## Current State

- Full shared FP16 timing sweep: passed.
- Full shared mixed timing sweep: passed.
- Feather kernels are runnable in both emu and timing on `gfx1151`.
- Shared deterministic harness plumbing now lives in `amd/tests/deterministic/internal/harness`.
- Shared gfx1151 sweep orchestration now lives in `amd/tests/deterministic/gfx1151/run_matrix.sh`.
- `run_anchored_harnesses.sh` is now a true anchored entrypoint instead of a full-matrix wrapper.
- `hsaco_runner` stays as the generic HSACO debug launcher and now reuses the shared harness base.
- RDNA3.5 emu paths now share an active-lane helper instead of repeating obvious wave32-sensitive `0..63` loops.
- Scratch sizing now fails closed in both emu and timing instead of quietly stopping on decode gaps.
- `v_cvt_f16_f32` now decodes and prints as a true one-source VOP3a op, matching execution.
- FLAT disassembly no longer aliases scratch-segment instructions as `global_*` just because `SADDR` is OFF.
- RDNA3.5 lookup now fails closed for divergent formats, and the currently observed Feather-shared opcodes are explicitly whitelisted instead of falling back silently.
- Deterministic Feather harness defaults now use `DefaultFeatherPath`, matching the current workspace naming.
- Emu `VOP2` dispatch now resolves one semantic operation name before execution instead of keeping RDNA3.5 name overrides and legacy opcode dispatch in parallel.
- Emu `SOPP`, `SOP2`, `SOPK`, and `DS` now follow the same semantic-name dispatch path, and emu barrier/endpgm control flow no longer re-checks legacy numeric aliases.
- Emu `VOP1`, `FLAT`, and `VOPC` now resolve semantic operation names before execution too, so the remaining name checks are helper lookups instead of competing dispatch paths.
- Safety tightening is complete; next work starts at structural cleanup.

## Next Steps

### Structural Changes

1. Make architecture/profile data the source of truth across runner, emu, timing, and driver.
   - Centralize wavefront size, register-file sizing, LDS sizing, SIMD count, and related gfx1151 properties.
   - Remove repeated string-based or ad hoc recomputation of architecture parameters.

2. Split architecture-specific timing-builder plumbing from shared platform wiring.
   - Deduplicate CP/CU registration and cache/TLB/address-translator wiring shared between timing builders.
   - Keep gfx1151-specific capacity/topology choices as data, not copied wiring code.

3. Replace the current RDNA3.5 decode override model with architecture-aware decode tables for divergent formats.
   - Do not keep growing the current "GCN3 base table plus emitted-subset overrides" approach indefinitely.
   - For RDNA3.5-divergent formats, use RDNA3.5-specific opcode maps so missing coverage fails explicitly instead of decoding to the wrong legacy instruction.

## Files To Keep In View

- `docs/gfx1151-rdna35-support-plan.md`
- `amd/tests/deterministic/gfx1151/run_matrix.sh`
- `amd/tests/deterministic/internal/harness/`
- `amd/tests/deterministic/mm_fp16_gfx1151/main.go`
- `amd/tests/deterministic/scaled_mm_gfx1151/main.go`
- `amd/tests/deterministic/hsaco_runner/main.go`
- `amd/emu/aluvop3p.go`
- `amd/emu/aluvopd.go`
- `amd/emu/alu.go`
- `amd/emu/computeunit.go`
- `amd/timing/cu/`
- `amd/timing/wavefront/`
- `amd/emu/isadebugger.go`
- `amd/insts/decodetable_rdna35.go`
- `amd/insts/disassembler.go`
- `amd/insts/inst_printer.go`
- `amd/samples/runner/`

## External References

When in doubt, refer to:
- `~/rdna35-isa-markdown/`
- `~/amd-llvm-project/`
- `~/rocm-systems/`
- `~/rocm-libraries/`

## Notes

- Always prefer information collected directly on this machine over other references as the source of truth.
- Prefer fail-closed behavior over silent wrong decode/exec.
- Prefer focused builds, traces, and harness runs over broad repo sweeps. Repo-wide tests and lint with tests enabled are partially blocked by unrelated missing generated mocks.
