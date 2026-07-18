# GFX1151 / RDNA3.5 Support Plan

## Objective

- Keep Feather `mm_fp16` and `scaled_mm` kernels correct on `gfx1151` in both emulation and timing.
- Calibrate the `gfx1151` timing model against the real Radeon 8060S so it explains the hardware behaviors that matter for Feather performance, not just total runtime.
- Prioritize the mechanisms that determine scheduler-driven compute-load overlap on RDNA3.5, since there is no `cp.async`-style software-managed async copy path here:
  - wave32 residency and WGP-level scheduling
  - instruction fetch / decode / prefetch behavior
  - WMMA and `v_dual_*` issue behavior
  - LDS / VMEM overlap, `s_waitcnt`, `s_clause`, `s_delay_alu`, `s_setprio`, and barrier behavior
- Keep support scoped to the instructions, resources, and timing behaviors the current Feather kernels actually use.

## Scope

- GPU target: Radeon 8060S
- Execution mode: wave32
- Routine timing-calibration tile: anchored Feather cases at `m=16`, `n=32`, `k=32`, config `1,1,2,1,2,false,false`
- Target workload to explain: large Feather GEMMs such as `M=N=K=4096`, validated through representative tiles rather than routine full-size simulation
- FP16 kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel_fp16.cu`
- Mixed-precision kernel family: `~/ComfyUI-FeatherOps/kernel/hip/hip_kernel.cu`

## Status

- `run_matrix.sh` is now the end-to-end `gfx1151` regression gate: it builds a small hardware oracle launcher, runs the exact Feather HSACO symbol on the real Radeon 8060S for each matrix case, and compares the simulator output against that raw hardware output via `-hardware-output`
- `-verify` remains available for local CPU-reference checks, but the matrix gate no longer depends on it
- The current `gfx1151` timing path already picks up RDNA3.5 profile values such as `wave32`, `40` CUs, `2` SIMD32 per CU, `16` waves per SIMD, and larger register files, but the underlying timing machinery is still the older generic CU model rather than a calibrated RDNA3.5 bottleneck model
- Timing runs now support `-report-wavefront-state`, `-report-frontend-state`, and `-report-scheduler-population`, which record per-CU wave-cycles, fetch traffic, and ready/running populations in machine-readable form
- The runner now wires `-metric-file-name` through to Akita's SQLite recorder, so timing probes persist their metrics under a stable filename instead of a random `akita_sim_*.sqlite3` path
- `amd/tests/deterministic/gfx1151/run_timing_probe.sh` is now the fast timing baseline runner for the anchored calibration tiles; per case it keeps:
  - raw SQLite metrics
  - `*.wavefront.tsv` aggregated wave-state summary
  - `*.frontend.tsv` aggregated front-end summary
  - `*.scheduler.tsv` aggregated scheduler population summary
  - `*.run.log` launch banner with launch shape and HSACO resource usage (`hsaco_vgpr`, `hsaco_sgpr`, LDS bytes, kernarg bytes)

## Timing Findings

- Hardware facts to match on this machine: `20` WGPs / `40` CUs, `4` SIMD32 per WGP, `1536` VGPR per SIMD, `128KB` LDS per WGP with `64KB` max per workgroup, and WMMA latency around `32` cycles
- The current scheduler and resource allocator are still CU-scoped; they do not yet model WGP-scoped residency, cross-CU workgroup placement inside a WGP, or the real LDS-sharing domain for Feather workgroups
- The current fetch/decode path is still a simple `64B` line fetch into a per-wave instruction buffer; it does not yet model instruction prefetch distance, front-end contention across resident waves, clause grouping, or instruction-size pressure from large encodings
- The current VALU timing path still treats RDNA3.5 WMMA and `v_dual_*` activity like generic SIMD execution; there is no dedicated WMMA pipe model or VOPD issue model yet
- The current LDS timing path is fixed-latency and does not yet expose queueing, bandwidth, bank conflicts, WGP-mode placement, or single-wave barrier special cases
- The current VMEM timing path is still generic and mostly FLAT-oriented; Feather timing work needs explicit `global_*` behavior, realistic refill overlap, and waitcnt-visible completion timing
- Only `s_waitcnt`, `s_barrier`, and `s_endpgm` have explicit timing behavior today; `s_clause`, `s_delay_alu`, `s_setprio`, and `buffer_gl0_inv` are not yet meaningful timing events
- Current anchored front-end baseline is dominated by `fetch_inflight`, not `fetch_pending_issue`:
  - `mm_fp16`: `fetch_inflight` ~78%, `decode_ready` ~16-17%, `fetch_pending_issue` ~5-6%, `fetch_requests` 65-68, `fetched_bytes` 4160-4352
  - `scaled_mm`: `fetch_inflight` ~78%, `decode_ready` ~17-18%, `fetch_pending_issue` ~4-5%, `fetch_requests` 74-87, `fetched_bytes` 4736-5568
- Current anchored scheduler baseline shows no inter-SIMD competition yet:
  - only `SIMD0` is populated on these one-wave tiles
  - CU-level `avg_ready_waves` is only ~0.10-0.13 while `avg_running_waves` is ~0.87-0.90
  - `max_ready_waves` and `max_running_waves` both stay at `1`
  - these anchored tiles are therefore useful as single-wave pipeline baselines, but not by themselves sufficient to calibrate WGP-level scheduling competition
- Current anchored timing-probe state mix for `mm_fp16` is dominated by `exec_lds` (~32-33%), `exec_valu` (~24-25%), `vmem_wait` (~15-16%), and `fetch_wait` (~8%); the current model already shows non-trivial front-end and memory overlap pressure even on the smallest anchored case
- Current anchored timing-probe state mix for `scaled_mm` shifts more weight into `exec_valu` (~34-37%) while keeping large `exec_lds` (~25-26%), `vmem_wait` (~11%), and `fetch_wait` (~9-11%) buckets; this is a good baseline for later WMMA/front-end calibration but is still simulator-side behavior, not hardware-calibrated truth

## Verification

- `go test ./amd/insts/...`
- `golangci-lint run ./amd/insts/... --tests=false --timeout=10m`
- `golangci-lint run ./amd/emu/... --tests=false --disable=funlen --disable=gocognit --timeout=10m`
- `golangci-lint run ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151 --timeout=10m`
- `go test ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151`
- `./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 full`
- `./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm full`
- `go build ./amd/timing/cu ./amd/samples/runner ./amd/tests/deterministic/mm_fp16_gfx1151 ./amd/tests/deterministic/scaled_mm_gfx1151`
- `./amd/tests/deterministic/gfx1151/run_timing_probe.sh mm_fp16 /tmp/gfx1151-mm-fp16-probe`
- `./amd/tests/deterministic/gfx1151/run_timing_probe.sh scaled_mm /tmp/gfx1151-scaled-mm-probe`

Individual tests:
- One-case FP16 spot check: `./amd/tests/deterministic/gfx1151/run_matrix.sh mm_fp16 anchored`
- One-case mixed-precision spot check: `./amd/tests/deterministic/gfx1151/run_matrix.sh scaled_mm anchored`

## Next Steps

1. Rebuild the structural machine model around WGPs.
   Make WGP the real residency and LDS-sharing domain, move from `2` SIMD32 per CU to `4` SIMD32 per WGP accounting, and represent `128KB` LDS per WGP with the `64KB` per-workgroup limit.
2. Replace the current generic occupancy math with RDNA3.5 allocation rules.
   Model the `1536` VGPR per SIMD limit, wave32 VGPR allocation granularity, SGPR pressure, LDS pressure, and the special case that single-wave workgroups do not consume a real barrier resource.
3. Re-run the anchored timing probes after the WGP and occupancy changes.
   Compare wave-state mixes, front-end metrics, and ready/running populations against the earlier baseline before moving on.
   If the anchored tiles still do not exercise scheduler competition, add one small supplemental multi-wave tile while keeping the routine baseline on the current anchored cases.
4. Give Feather's control instructions explicit timing meaning.
   Calibrate `s_clause`, `s_delay_alu`, `s_setprio`, `s_waitcnt`, `s_barrier`, and eventually `buffer_gl0_inv` with focused clause/no-clause, priority, waitcnt, and barrier-placement experiments.
5. Calibrate the math pipes.
   Add dedicated timing paths for `v_wmma_f32_16x16x16_f16` and the emitted `v_dual_*` pairs, then quantify interference between WMMA, unpack/permute work, and front-end pressure.
6. Calibrate LDS.
    Replace the fixed-latency LDS path with queue- and bandwidth-aware timing, then measure `ds_load_b128`, `ds_store_b128`, `ds_store_b16_d16_hi`, transpose-style loops, and barrier-heavy kernels against `LDSBankConflict` trends and ATT timelines.
7. Calibrate VMEM and caches.
    Add explicit timing for the `global_load_b128`, `global_store_b128`, and `global_load_u16` traffic Feather uses, then measure coalescing, alignment, cache-fit, and refill behavior before promoting `buffer_gl0_inv` to a real timing event.
8. Validate the calibrated model against representative Feather behavior.
    Re-run the selected timing probes and matrix gates and require the simulator to explain blocked reasons and overlap trends, not only total runtime, before using it to reason about optimization opportunities.

## References

When in doubt, check:
- `~/rdna35-isa-markdown/`
- `~/amd-llvm-project/`

## Notes

- Always prefer information collected from hardware on this machine over other references as the source of truth.
- Prefer explicit decode and execution failures over silent legacy fallthrough.
- Prefer focused test and lint over broad repo sweeps. Repo-wide tests and lint with tests enabled are partially blocked by unrelated missing generated mocks in packages such as `amd/benchmarks/dnn/training`, `amd/timing/rob`, and `amd/emu` tests.
