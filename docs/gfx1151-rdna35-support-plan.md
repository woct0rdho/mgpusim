# GFX1151 / RDNA3.5 Support Plan

## Goal

- Run real `gfx1151` HIP kernels functionally in MGPUSim.
- Bring up the FP16 kernel first, then the mixed-precision kernel.
- After functional bring-up, build a timing model that is useful for bottleneck analysis.

## Current Status

- Main bring-up harness: `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35`
- Current FP16 kernel symbol:
  - `_ZN12_GLOBAL__N_114mm_fp16_kernelILi1ELi1ELi2ELi1ELi2ELb0ELb0EEEvPK6__halfS3_S3_PS1_llli`
- Current live status:
  - kernel launch works
  - early scalar setup works
  - first global-memory staging path works
  - first LDS staging block works
  - first live `VOPD` block works
  - live `VOP3P` decode reaches the first WMMA instruction
  - first live WMMA pair executes
  - emitted `v_pk_add_f16` follow-on executes
  - post-WMMA `v_or3_b32` executes
  - RDNA3.5 `s_cselect_b32` now executes in the FP16 epilogue path
  - the default deterministic FP16 configuration runs end-to-end with expected zero output
  - checker-pattern FP16 inputs now run end-to-end with exact half-output verification
  - checker+bias and larger `32x64x32` multi-workgroup checker runs complete in the deterministic harness
- Immediate focus has shifted from basic instruction bring-up to broader specialization coverage and mixed-precision follow-on.

## What Already Works

### Foundations

- explicit `RDNA35` / `gfx1151` architecture target exists
- wave32-aware launch and register-allocation groundwork exists
- initial `gfx1151` timing skeleton exists
- raw `[]byte` kernarg launch path works
- deterministic external-HSACO runner exists
- deterministic FP16 bring-up fixture exists
- deterministic FP16 harness now supports both zero and nonzero checker-pattern validation
- extracted V5 kernel symbols now normalize `KernelCodeEntryByteOffset` correctly

### Functional Path Proven In The Live FP16 Kernel

1. Control and launch path
- `s_clause`
- `s_delay_alu`
- `s_waitcnt`
- `s_setprio`
- `s_barrier`
- `buffer_gl0_inv`

2. Operand and register handling
- RDNA3.5 `null` operand mapping
- RDNA3.5 `m0` mapping
- RDNA3.5 `ttmp0-15` mapping
- correct low-32-bit `exec_lo` writes in emulation

3. Scalar memory and scalar ALU subset
- `s_load_b128`
- `s_load_b256`
- `s_cselect_b32`
- `s_lshl_b32`
- `s_lshl_b64`
- `s_lshr_b32`
- `s_lshr_b64`
- `s_ashr_i32`
- `s_or_b32`
- `s_mul_i32`
- `s_mul_hi_u32`

4. Vector ALU subset
- VOP2:
  - `v_lshlrev_b32_e32`
  - `v_lshrrev_b32_e32`
  - `v_ashrrev_i32_e32`
  - `v_and_b32_e32`
  - `v_or_b32_e32`
  - `v_add_nc_u32_e32`
- VOP3 / VOP3b:
  - `v_mul_lo_u32`
  - `v_mad_u64_u32`
  - `v_add3_u32`
  - `v_lshl_or_b32`
  - `v_lshlrev_b64`
  - `v_add_co_u32`
  - `v_add_co_ci_u32_e64`
- Compare path:
  - `v_cmp_gt_u32_e64`
  - `v_cmp_eq_u32_e64`
  - `v_or3_b32`

5. Memory path
- global / flat OFF handling for RDNA3.5
- `global_load_b128`
- `global_store_b128`
- `ds_store_b128`
- `ds_load_b128`
- `ds_store_b16`
- `ds_store_b16_d16_hi`

6. VOPD and instruction fetch
- first live `VOPD` block executes in the real FP16 kernel path
- literal-bearing 12-byte instructions now decode in emulation fetch
- currently supported live `VOPD` subset:
  - `v_dual_mov_b32`
  - `v_dual_add_nc_u32`
  - `v_dual_lshlrev_b32`

7. Live `VOP3P` decode and printing
- `v_wmma_f32_16x16x16_f16`
- `v_pk_add_f16`
- the default FP16 kernel now decodes the live bytes at `CC404009 1C264B35` as:
  - `v_wmma_f32_16x16x16_f16 v[9:16], v[53:60], v[37:44], v[9:16]`

8. Minimal live `VOP3P` execution
- `v_wmma_f32_16x16x16_f16`
- `v_pk_add_f16`
- the deterministic FP16 kernel now advances through the first WMMA pair before surfacing the next real decode gap

## Verification

- `go test ./amd/insts`
- `go build ./amd/emu`
- `go build ./amd/tests/deterministic/mm_fp16_gfx1151`
- `golangci-lint run ./amd/insts --tests=false --timeout=10m`
- `golangci-lint run ./amd/emu --tests=false --timeout=10m`
- `golangci-lint run ./amd/tests/deterministic/mm_fp16_gfx1151 --timeout=10m`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35`
  - the default deterministic FP16 configuration completes successfully
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker -bias`
- `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -arch rdna35 -input-pattern checker -m 32 -n 64 -k 32`

Known unrelated limitation:

- `go test ./amd/emu` is still blocked by missing generated `MockPageTable` definitions in existing test files

## Next Concrete Steps

### 1. Broaden FP16 Coverage

Goal:

- move from one fixed FP16 bring-up case to a representative FP16 subset

Work:

- run additional FP16 kernel specializations already present in the HSACO
- validate more tile-specialization families from the HSACO, not just the default `ILi1ELi1ELi2ELi1ELi2...` kernel
- keep extending deterministic cases that numerically exercise WMMA and the packed FP16 epilogue
- keep the plan file current and commit each completed step

Success criteria:

- representative FP16 configurations run correctly

### 2. Mixed-Precision Follow-On

Goal:

- extend the FP16 substrate into the real mixed-precision kernel family

Work:

- add `v_perm_b32`
- add `global_load_u16`
- handle the mixed-precision-specific FP8 unpack path

Success criteria:

- one fixed mixed-precision configuration runs correctly

## Expected Near-Term Blockers After WMMA

- additional WMMA instructions in the loop body
- packed FP16 accumulation and store path
- later DS/global-memory semantic gaps
- final output writeback validation

## Hardware And Workload Target

- GPU: Radeon 8060S
- ISA: `gfx1151` / RDNA3.5
- execution mode: wave32
- first full-kernel target:
  - `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- next full-kernel target:
  - `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Later Work

### Functional Milestones

1. one FP16 configuration runs correctly
2. representative FP16 configurations run correctly
3. one mixed-precision configuration runs correctly
4. representative mixed-precision configurations run correctly

### Timing Milestones

1. replace the rough `gfx1151` timing skeleton with RDNA3.5-shaped resources
2. add timing for WMMA, VOPD, LDS, and VMEM operations used by the kernels
3. expose blocked reasons and utilization for bottleneck analysis
4. calibrate against microkernels, then FP16, then mixed precision

## Notes

- RDNA3.5 should not be implemented as “more CDNA3”.
- The compiler-emitted ISA matters more than source-level builtin lists.
- The current timing skeleton is scaffolding only, not a trustworthy performance model.
- Targeted builds and focused tests are currently more reliable than broad `go test` sweeps because some repository tests still depend on missing generated mocks.
