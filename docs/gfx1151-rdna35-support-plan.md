# GFX1151 / RDNA3.5 Support Plan

## Goal

- Run real `gfx1151` HIP kernels functionally in MGPUSim.
- Stabilize FP16 first, then mixed precision.
- After functional coverage is trustworthy, build a timing model useful for bottleneck analysis.

## Target

- GPU target: Radeon 8060S
- ISA target: `gfx1151` / RDNA3.5
- Execution mode: wave32
- FP16 kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Mixed kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Current Status

- The FP16 deterministic path is stable enough to run as a regression matrix.
- The default mixed-precision configuration now runs end to end with deterministic validation.
- The active primary frontier is broader mixed coverage beyond the default `fp8e4m3` path.
- The remaining secondary FP16 expansion item is the first taller `repeat_m=2` family.

## Verified FP16 Baseline

- Default FP16 case with `-input-pattern zero` passes.
- Default FP16 case with `-input-pattern checker` passes.
- Default FP16 case with `-input-pattern checker -bias` passes.
- Larger `32x64x32` multi-workgroup checker case passes.
- Non-default wide-N specialization `1,2,2,1,2,false,false` passes at `M=16, N=64, K=32`.
- Non-default unroll-4 specialization `1,1,4,1,2,false,false` passes at `M=16, N=32, K=64`.
- The repeatable FP16 regression matrix passes via `amd/tests/deterministic/mm_fp16_gfx1151/run_regression_matrix.sh`.

## Active Harnesses

- FP16 harness: `amd/tests/deterministic/mm_fp16_gfx1151`
- FP16 regression matrix: `amd/tests/deterministic/mm_fp16_gfx1151/run_regression_matrix.sh`
- Mixed bring-up harness: `amd/tests/deterministic/scaled_mm_gfx1151`
- The mixed harness now generates deterministic checker-pattern inputs and exact bf16 reference outputs.

## Recently Closed Gaps

- `VOP3P` decode and execution for `v_wmma_f32_16x16x16_f16` and `v_pk_add_f16`
- RDNA3.5 emitted control and ALU gaps now covered: `v_cndmask_b32_e64`, `v_bfe_u32`, `v_bfe_i32`, `v_perm_b32`, `v_lshl_add_u32`, `v_add_lshl_u32`, `v_and_or_b32`, `v_or3_b32`, `v_mul_hi_u32_u24`, `s_cselect_b32`, and `s_mul_hi_u32`
- RDNA3.5 `v_mad_i32_i24` decode / execution alias at `VOP3a` opcode `522`
- RDNA3.5 literal-bearing `VOP3a` decode now handles the emitted literal form used by widened kernels.
- FP16 launch geometry is derived from the selected specialization rather than hardcoded.
- The mixed harness validates the default config with deterministic checker inputs both with and without scale+bias.

## Current Frontiers

### Mixed Precision

- Validated config: `1,1,2,1,2,false,false`
- Verified run: checker pattern, no scale, no bias
- Verified run: checker pattern with `-scale -bias`
- Next mixed target: the same default shape with `use_fp8_e5m2=true`, then wider specialization coverage.

### FP16 Follow-On

- First taller FP16 family still blocked: `1,1,2,2,2,false,false`
- Current blocker there: unimplemented `SOP2` opcode `22`
- This is now secondary to broader mixed coverage, but still the next FP16 coverage expansion item.

## Next Concrete Steps

### 1. Broaden mixed coverage

Work:

- Validate the same default specialization with `use_fp8_e5m2=true`.
- If it fails, record the first live blocker with exact opcode, bytes, and PC.
- If it passes, widen mixed coverage to the next emitted specialization family.

Success criteria:

- Mixed validation extends beyond the default `fp8e4m3` case and either exposes the next real blocker or validates another live specialization.

### 2. Turn mixed bring-up into one validated case

Work:

- Keep `amd/tests/deterministic/scaled_mm_gfx1151` as the main mixed harness.
- Preserve the validated default `fp8e4m3` case as a regression anchor while adding more coverage.

Success criteria:

- The validated default mixed case stays green while broader mixed coverage expands.

### 3. Return to taller FP16 coverage

Work:

- Resume the `1,1,2,2,2,false,false` FP16 family after the mixed default path is less volatile.
- Map `SOP2` opcode `22` to the emitted instruction and implement the minimum required support.
- Add the first validated `repeat_m=2` case to the FP16 regression matrix.

Success criteria:

- At least one `repeat_m=2` FP16 family moves from blocker discovery into exact-checker validation.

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

## Verification

- `go test ./amd/insts`
- `go build ./amd/emu`
- `golangci-lint run ./amd/insts --tests=false --timeout=10m`
- `golangci-lint run ./amd/emu --tests=false --timeout=10m`
- `golangci-lint run ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151 --timeout=10m`
- `./amd/tests/deterministic/mm_fp16_gfx1151/run_regression_matrix.sh`
- `go run ./amd/tests/deterministic/scaled_mm_gfx1151 -arch rdna35`
- `go run ./amd/tests/deterministic/scaled_mm_gfx1151 -arch rdna35 -scale -bias`

## Constraints

- `go test ./amd/emu` is still blocked by missing generated `MockPageTable` definitions in existing test files.
- The current `gfx1151` timing model is scaffolding only and is not yet a trustworthy RDNA3.5 performance model.

## References

- `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`
- `~/rocm-libraries/`
- `~/rdna35-isa-markdown/rdna35_instruction_set_architecture.md`

## Notes

- RDNA3.5 should not be implemented as "more CDNA3".
- The compiler-emitted ISA matters more than source-level builtin lists.
- Targeted builds and focused validation are more reliable than broad `go test` sweeps while unrelated mock-generation gaps remain.
