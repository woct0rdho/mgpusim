# GFX1151 / RDNA3.5 Support Plan

## Objective

- Make the Feather timing path verify on `gfx1151` / RDNA3.5.
- Current goal: pass the full shared autotune timing matrix for both FP16 and mixed Feather kernels.
- Keep timing support scoped to the instructions and resources the Feather kernels actually use.

## Scope

- GPU target: Radeon 8060S
- Execution mode: wave32
- FP16 kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Mixed kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Active Gates

- FP16 timing gate: `go run ./amd/tests/deterministic/mm_fp16_gfx1151 -timing -gpu gfx1151 -arch rdna35 -verify -disable-rtm -kernel-config 1,1,2,1,2,false,false -m 16 -n 32 -k 32 -input-pattern checker`
- FP16 timing bias gate: same FP16 command with `-bias`
- Mixed timing gate: `go run ./amd/tests/deterministic/scaled_mm_gfx1151 -timing -gpu gfx1151 -arch rdna35 -verify -disable-rtm -kernel-config 1,1,2,1,2,false,false -m 16 -n 32 -k 32`
- Timing ISA trace for the FP16 gate: same FP16 command with `-debug-isa`

## Current Status

- Deterministic FP16 and mixed harnesses exist and their anchored functional sweeps are green.
- The shared `gfx1151` autotune matrix is anchored in `amd/tests/deterministic/gfx1151/autotune_configs.txt`.
- Local AMD LLVM confirms `gfx1151 -> {11,5,1}` and `106` addressable SGPRs, so `amd/arch/rdna35.go` matches compiler behavior.
- The deterministic Feather harnesses now launch total work-item grid sizes instead of passing HIP block counts straight into HSA `GridSize*` fields.
- The smallest FP16 checker gate now passes in both emulation and timing.
- The smallest FP16 bias gate now also passes in both emulation and timing.
- The smallest mixed gate now passes in both emulation and timing.
- The previously stuck FP16 timing config `1,2,4,1,2,false,false` now passes again; its pre-retirement stall was a dispatch admission bug, not a CU execution deadlock.
- The `gfx1151` timing builder now expands RDNA3.5's `106` SGPRs-per-wavefront into a per-CU SGPR budget based on the configured SIMD count and wave-pool size, so 2-wave unroll-4 work-groups can be admitted.
- The previously stuck FP16 timing config `1,8,2,1,2,false,true` now also passes again; that stall was another dispatch admission bug, this time from undersizing RDNA3.5 wave32 VGPR capacity.
- The `gfx1151` timing builder now sizes each RDNA3.5 SIMD to the local ISA / LLVM `1.5x VGPR` budget (`1536` wave32 VGPRs per SIMD), and the timing CU register file derives its per-lane stride from the configured SIMD VGPR capacity instead of assuming `256` VGPRs per lane.
- The full FP16 timing autotune sweep is now green across every shared numeric config, both `enable_a_wsgr` settings, both `enable_b_prefetch` settings, and both checker input variants.
- The smallest mixed scale+bias timing gate now also passes again.
- The full mixed timing autotune sweep is now green across every shared numeric config, both `enable_a_wsgr` settings, both FP8 format toggles, and both plain and `-scale -bias` variants.
- Timing now allocates per-wave scratch, sizes it from decoded scratch accesses, and executes scratch FLAT ops locally, so the former `1,1,2,4,4` timing-only page fault is gone.
- That `1,1,2,4,4` failure was not an LDS store bug: the packed FP16 source VGPRs were already wrong before `ds_store_b16*`, because RDNA3.5 VOP3a `v_cvt_f16_f32` was not decoding its half-destination bit (`OpSelHi`) and was overwriting the low half twice.
- The RDNA3.5 disassembler/printer now tracks VOP3a `v_cvt_f16_f32` half destinations, so ISA traces match the actual `v134.l` / `v134.h` style packing sequence used by the failing kernel.
- The mixed scale+bias bring-up needed two separate fixes after decode was corrected: RDNA3.5 `v_add_f32_e32` / `v_sub_f32_e32` / `v_subrev_f32_e32` must dispatch by decoded instruction name in the shared VOP2 emulator, and the timing CU must zero-extend `FLAT opcode 18` from two bytes instead of one when handling `global_load_u16` returns.

- Transaction-group retirement for split SMEM and VMEM now waits for all coalesced pieces.
- The timing scoreboard tracks implicit `SCC`, `VCC`, and `EXEC` dependencies used by emitted branch and select instructions.
- V5 work-item IDs are packed into `v0` for `gfx1151` instead of using the legacy `v0`/`v1`/`v2` layout.
- Wave32 `EXEC` writes are clamped to active lanes, and `EXECHI` behavior is preserved for wave64 only.
- Gfx11 FLAT address formation now honors SAddr OFF/null handling like emulation.
- Timing `-debug-isa` now emits per-CU ISA traces for the tiny FP16 reproducer.
- Single-address LDS ops now consume the already-decoded combined byte offset in the shared emu DS path.
- RDNA3.5 VOP1 `v_cvt_f16_f32` now decodes 16-bit `.l` / `.h` destinations correctly and preserves the untouched half of the destination VGPR.
- RDNA3.5 opcode `29` now decodes and executes as a 128-bit global store for the Feather FP16 epilogue.
- RDNA3.5 VOP2 opcodes `8` and `9` now decode and execute as `v_mul_f32_e32` and `v_mul_i32_i24_e32` for the mixed BF16 epilogue instead of falling back to legacy integer multiplies.
- RDNA3.5 VOPC opcode `0xCA` now remaps to the emitted `v_cmpx_eq_u32_e32` and functional emulation now applies `cmpx` results to `EXEC` instead of clobbering `VCC`.
- RDNA3.5 SOP2 opcode `34` now remaps to `s_and_not1_b32`, which the FP16 bias epilogue uses before its split global writeback.

## Next Steps

1. Keep spot-checking the smallest FP16 and mixed timing gates when touching RDNA3.5 decode or CU timing paths.
2. Only widen RDNA3.5 support when new Feather kernels require additional instructions or resources.
3. Resolve the unrelated generated-mock and pre-existing lint blockers before treating broader AMD package sweeps as authoritative again.

## Files To Keep In View

- `docs/gfx1151-rdna35-support-plan.md`
- `amd/tests/deterministic/mm_fp16_gfx1151/main.go`
- `amd/tests/deterministic/scaled_mm_gfx1151/main.go`
- `amd/emu/aluvop3p.go`
- `amd/timing/cu/`
- `amd/timing/wavefront/`
- `amd/emu/isadebugger.go`
- `amd/samples/runner/`

## External References

When in doubt, refer to:
- `~/rdna35-isa-markdown/`
- `~/amd-llvm-project/`
- `~/rocm-systems/`
- `~/rocm-libraries/`

## Notes

- Always prefer information collected directly on this machine over other references as the source of truth.
- Prefer focused builds, traces, and harness runs over broad repo sweeps.
- Repo-wide AMD tests and lint with tests enabled are still partially blocked by unrelated missing generated mocks.
- Treat the current timing model as correctness bring-up scaffolding while scaling beyond the smallest passing Feather gates.
