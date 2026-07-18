# GFX1151 / RDNA3.5 Support Plan

## Objective

- Keep Feather kernels working on `gfx1151` in emulation and timing.
- Keep support scoped to the instructions and resources the current Feather kernels actually use.

## Scope

- GPU target: Radeon 8060S
- Execution mode: wave32
- FP16 kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Mixed-precision kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Status

- Structural cleanup is complete for the current bring-up tracker:
- architecture and profile defaults were centralized in `amd/arch`
- shared timing-builder CP and fabric wiring were extracted from the per-GPU builders
- RDNA3.5 now owns dedicated decode tables for the divergent formats; the old `GCN3 base table + RDNA35 override/allowlist` path is gone
- Current RDNA3.5 decode policy remains fail-closed for the divergent formats, with only the observed shared Feather subset listed explicitly in the RDNA3.5 tables
- The remaining full-matrix regressions were closed by adding the wider Feather-emitted shared subset used by the larger wave32 kernels:
- shared `VOPC` `u32` compares: `v_cmp_eq_u32_e32`, `v_cmp_gt_u32_e32`, `v_cmp_ne_u32_e32`, `v_cmpx_gt_u32_e32`
- shared `SOPP` `s_nop`
- shared `SOP2` `s_or_not1_b32`
- shared `SOP1` `s_and_not1_saveexec_b32`
- emu now recognizes the new RDNA35 alias paths for `v_cmpx_gt_u32_e32`, `s_or_not1_b32`, and `s_and_not1_saveexec_b32`
- `run_matrix.sh` is now the end-to-end `gfx1151` regression gate: it builds a small hardware oracle launcher, runs the exact Feather HSACO symbol on the real Radeon 8060S for each matrix case, and compares the simulator output against that raw hardware output via `-hardware-output`
- `-verify` remains available for local CPU-reference checks, but the matrix gate no longer depends on it

## Verification

- `go test ./amd/insts/...`
- `golangci-lint run ./amd/insts/... --tests=false --timeout=10m`
- `golangci-lint run ./amd/emu/... --tests=false --disable=funlen --disable=gocognit --timeout=10m`
- `golangci-lint run ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151 --timeout=10m`
- `go test ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151`
- `./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 full`
- `./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm full`

Individual tests:
- One-case end-to-end spot check: `./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored`
- One-case mixed-precision spot check: `./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored`

## References

When in doubt, check:
- `~/rdna35-isa-markdown/`
- `~/amd-llvm-project/`

## Notes

- Always prefer information collected from hardware on this machine over other references as the source of truth.
- Prefer explicit decode and execution failures over silent legacy fallthrough.
- Prefer focused test and lint over broad repo sweeps. Repo-wide tests and lint with tests enabled are partially blocked by unrelated missing generated mocks in packages such as `amd/benchmarks/dnn/training`, `amd/timing/rob`, and `amd/emu` tests.
