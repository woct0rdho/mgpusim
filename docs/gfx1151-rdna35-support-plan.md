# GFX1151 / RDNA3.5 Support Plan

## Goal

- Run real `gfx1151` HIP kernels functionally in MGPUSim.
- Prove FP16 first, then mixed precision.
- After functional coverage is stable, build a timing model that is useful for bottleneck analysis.

## Target

- GPU target: Radeon 8060S
- ISA target: `gfx1151` / RDNA3.5
- Execution mode: wave32
- First kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Next kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Current Baseline

- Main bring-up harness: `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35`
- The default `gfx1151` FP16 specialization now runs end to end in emulation.
- The harness no longer only checks a zero-output smoke case; it now performs exact half-bit output verification.
- The harness no longer hardcodes the default specialization's launch geometry; it now derives block size, grid shape, and chunking from the selected kernel specialization.
- A repeatable FP16 regression matrix now exists at `amd/tests/deterministic/mm_fp16_gfx1151/run_regression_matrix.sh`.
- Immediate focus is now the next remaining FP16 widening blocker in the `repeat_m=2` family, then mixed precision.

## Verified Coverage

- Default FP16 case with `-input-pattern zero` passes.
- Default FP16 case with `-input-pattern checker` passes.
- Default FP16 case with `-input-pattern checker -bias` passes.
- Larger `32x64x32` multi-workgroup checker case passes.
- Non-default `1,2,2,1,2,false,false` wide-N specialization passes with exact checker-pattern validation at `M=16, N=64, K=32`.
- Non-default `1,1,4,1,2,false,false` specialization passes with exact checker-pattern validation at `M=16, N=32, K=64`.
- The named FP16 regression matrix passes end to end.
- The harness now pre-packs `B` into the kernel's expected layout and computes exact CPU-side expected outputs for comparison.

## Implemented Support Proven By The Current FP16 Path

- RDNA3.5 live decode and printing for `VOP3P` needed by the FP16 kernel.
- Emulation support for the live `VOP3P` subset currently exercised:
  - `v_wmma_f32_16x16x16_f16`
  - `v_pk_add_f16`
- Additional live instruction gaps closed on this path:
  - RDNA3.5 `v_cndmask_b32_e64`
  - `v_and_or_b32`
  - `v_or3_b32`
  - RDNA3.5 `s_cselect_b32`
- RDNA3.5 literal-bearing `VOP3a` decode now handles the emitted `v_and_or_b32` form used in widened FP16 kernels.
- The verified FP16 path now covers the kernel launch path, global/LDS staging used by the baseline kernel, the live `VOPD` subset already exercised by that kernel, the WMMA loop body, and the packed FP16 epilogue used by the checked cases.

## Verification

- `go test ./amd/insts`
- `go build ./amd/emu`
- `go build ./amd/tests/deterministic/mm_fp16_gfx1151`
- `golangci-lint run ./amd/insts --tests=false --timeout=10m`
- `golangci-lint run ./amd/emu --tests=false --timeout=10m`
- `golangci-lint run ./amd/tests/deterministic/mm_fp16_gfx1151 --timeout=10m`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker -bias`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker -m 32 -n 64 -k 32`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -kernel-config 1,2,2,1,2,false,false -m 16 -n 64 -k 32 -input-pattern checker`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -kernel-config 1,1,4,1,2,false,false -m 16 -n 32 -k 64 -input-pattern checker`
- `./amd/tests/deterministic/mm_fp16_gfx1151/run_regression_matrix.sh`

Known unrelated limitation:

- `go test ./amd/emu` is still blocked by missing generated `MockPageTable` definitions in existing test files.

## Known Gaps

- FP16 coverage now includes multiple non-default specializations, but taller `repeat_m=2` families are not yet promoted into the verified set.
- `1,1,2,2,2,false,false` currently reaches an unimplemented `SOP2` opcode `22` after the `VOP3a` widening blockers were cleared.
- Mixed-precision `gfx1151` kernels have not been run through the same end-to-end deterministic validation flow yet.
- The current `gfx1151` timing model remains scaffolding, not a trustworthy RDNA3.5 performance model.

## Next Concrete Steps

### 1. Close the next FP16 widening blockers from real runs

Work:

- Map the new `SOP2` opcode `22` surfaced by `1,1,2,2,2,false,false` to the compiler-emitted instruction.
- Implement the smallest scalar decode and emulation subset needed to advance the first `repeat_m=2` FP16 family.
- Promote that family into the verified regression matrix if it validates.

Success criteria:

- At least one `repeat_m=2` FP16 family moves from blocker discovery into exact-checker validation.

### 2. Start mixed-precision blocker discovery from a real kernel run

Work:

- Run the mixed-precision kernel family through the deterministic or external-HSACO path.
- Record the first failing instruction or semantic gap with the opcode bytes and PC, rather than guessing from source.
- Use that first real blocker to define the next bring-up slice.

Likely early candidates:

- `v_perm_b32`
- `global_load_u16`
- FP8 unpack path support

Success criteria:

- The first mixed-precision blocker is reproduced and documented in this plan.

### 3. Bring up one fixed mixed-precision case

Work:

- Implement the smallest missing instruction and data-path subset needed for the first mixed-precision kernel slice.
- Add deterministic validation for that fixed case, following the FP16 harness pattern.

Success criteria:

- One mixed-precision configuration runs end to end with deterministic validation.

## Longer-Term Milestones

### Functional

1. Representative FP16 specialization coverage runs correctly.
2. One mixed-precision configuration runs correctly.
3. Representative mixed-precision coverage runs correctly.

### Timing

1. Replace the current `gfx1151` timing skeleton with RDNA3.5-shaped resources.
2. Add timing for WMMA, `VOPD`, LDS, VMEM, and auxillary operations such as `set_prio` used by the target kernels.
3. Expose blocked reasons and utilization for bottleneck analysis.
4. Calibrate against microkernels, then FP16, then mixed precision.

## References

- `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`
- `~/rocm-libraries/`
- `~/rdna35-isa-markdown/rdna35_instruction_set_architecture.md`

## Notes

- RDNA3.5 should not be implemented as "more CDNA3".
- The compiler-emitted ISA matters more than source-level builtin lists.
- Targeted builds and focused validation are currently more reliable than broad `go test` sweeps because some repository tests still depend on missing generated mocks.
