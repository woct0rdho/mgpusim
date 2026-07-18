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

- Deterministic harnesses exist for both kernels and can sweep full autotune config lists directly.
- The FP16 full autotune sweep now completes across every listed config, both boolean variants, and both checker / checker+bias modes.
- The mixed full autotune sweep now completes across every listed config, both FP8 input types, and both checker / checker+scale+bias modes.
- The shared gfx1151 autotune matrix is now anchored in-repo, and both sweep entry points consume the same canonical config list.

## Active Harnesses

- FP16 harness: `amd/tests/deterministic/mm_fp16_gfx1151`
- FP16 full autotune sweep: `amd/tests/deterministic/mm_fp16_gfx1151/run_all_autotune_configs.sh`
- Mixed harness: `amd/tests/deterministic/scaled_mm_gfx1151`
- Mixed full autotune sweep: `amd/tests/deterministic/scaled_mm_gfx1151/run_all_autotune_configs.sh`
- Shared autotune config anchor: `amd/tests/deterministic/gfx1151/autotune_configs.txt`
- Combined anchored sweep runner: `amd/tests/deterministic/gfx1151/run_anchored_harnesses.sh`
- The mixed harness generates deterministic checker-pattern inputs and exact bf16 reference outputs.

## Next Concrete Steps

### 1. Move beyond deterministic bring-up

Work:

- Use the deterministic FP16 and mixed sweeps as regression gates while broadening coverage to less curated real-kernel launches.
- Start prioritizing remaining ISA gaps by what real `gfx1151` kernels hit outside the deterministic harnesses.

Success criteria:

- New functional gaps show up as concrete opcode / launch failures rather than regressions in the existing sweep harnesses.

## Longer-Term Milestones

### Timing

1. Replace the current `gfx1151` timing skeleton with RDNA3.5-shaped resources.
2. Add timing for WMMA, `VOPD`, LDS, VMEM, and auxillary operations such as `set_prio` used by the target kernels.
3. Expose blocked reasons and utilization for bottleneck analysis.
4. Calibrate against microkernels, then FP16, then mixed precision.

## Verification

- `go test ./amd/emu/wavefront.go ./amd/emu/wavefront_test.go ./amd/emu/emu_test.go --ginkgo.focus=Wavefront`
- `go build ./amd/emu`
- `go test ./amd/insts`
- `golangci-lint run ./amd/insts --tests=false --timeout=10m`
- `golangci-lint run ./amd/emu --tests=false --timeout=10m`
- `golangci-lint run ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151 --timeout=10m`
- `bash -n ./amd/tests/deterministic/mm_fp16_gfx1151/run_all_autotune_configs.sh`
- `bash -n ./amd/tests/deterministic/scaled_mm_gfx1151/run_all_autotune_configs.sh`
- `bash -n ./amd/tests/deterministic/gfx1151/run_anchored_harnesses.sh`
- `./amd/tests/deterministic/mm_fp16_gfx1151/run_all_autotune_configs.sh`
- `go run ./amd/tests/deterministic/scaled_mm_gfx1151 -arch rdna35`
- `go run ./amd/tests/deterministic/scaled_mm_gfx1151 -arch rdna35 -scale -bias`
- `./amd/tests/deterministic/scaled_mm_gfx1151/run_all_autotune_configs.sh`
- `./amd/tests/deterministic/gfx1151/run_anchored_harnesses.sh`

## References

- `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`
- `~/rocm-libraries/`
- `~/rdna35-isa-markdown/rdna35_instruction_set_architecture.md`

## Notes

- The compiler-emitted ISA matters more than source-level builtin lists.
- Targeted builds and focused validation are more reliable than broad `go test` sweeps. `go test ./amd/emu` is blocked by missing generated `MockPageTable` definitions in existing test files.
- Repo-wide AMD lint with tests enabled is blocked by unrelated missing generated mocks in existing test packages such as `amd/benchmarks/dnn/training/optimization`.
- The current `gfx1151` timing model is scaffolding only and is not yet a trustworthy RDNA3.5 performance model.
