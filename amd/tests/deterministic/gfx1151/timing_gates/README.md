# gfx1151 Timing Gates

`run_timing_gates.sh` is the centralized runner for the gfx1151 microkernel timing gates. It generates current-model sweeps from tracked case manifests, runs the checked-in comparators, and validates against compact hardware baselines stored in `references/`. Required validation does not read any home-directory temporary artifact tree.

## Usage

Run all gates (`~3.7 min` on 32 cores across 2,662 simulations):

```bash
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --jobs 32
```

Run selected probes, reuse existing model outputs, or keep the work directory:

```bash
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes lds,wmma
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes load-use,issue-scale --jobs 8
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --work-dir /tmp/gates --reuse-models
./amd/tests/deterministic/gfx1151/run_timing_gates.sh --probes issue-scale --keep-work-dir
```

Model outputs default to a fresh system temporary directory and are removed on exit unless `--work-dir` or `--keep-work-dir` is supplied. Missing probe fatbin objects are built with the corresponding `hip/build.sh` script.

## Tracked layout

- `run_timing_gates.py`: builds probe binaries in parallel (`~1 s`), expands manifests using compact deterministic model repeat pairs (decoupled from hardware `(256, 1024)` repeats without altering `references/`), schedules all selected probes in one global longest-first `ThreadPoolExecutor` worker pool, and invokes the comparators.
- `compare_lds_fragment.py`, `compare_wmma_pmc.py`, `compare_load_use.py`, `compare_issue_scale.py`, `compare_wmma_hazard.py`, `compare_vmem_burst.py`, `compare_load_wmma.py`, `compare_cache_hierarchy_bw.py`, `compare_launch_epilogue_valu.py`, `compare_mm_fp16.py`, `compare_attn_pipe.py`: tracked comparators.
- `manifests/`: case lists and exact model arguments for all eleven probes.
- `references/`: compact hardware baseline slopes/counters extracted from calibrated 1500/2500 MHz SCLK and 1600 MHz FCLK captures. Raw hardware logs and ATT traces are not required for validation.

## Gate scope and tracked residuals

- `lds`: `420` cycle cells and `1611` PMC checks. `4` documented residuals (`s1_filler_f8`, `s1/s2_*_b256:SQ_WAIT_INST_LDS`, `s3_frag_wmma1_d0_p144_mffff:SQ_WAIT_CNT_LGKM`).
- `wmma`: `54` cells (`1.2%` MAPE, `5%` wait-sum, exact instruction/I-cache/fetch-wait checks). `0` residuals.
- `load-use`: `88` cells (`s_getreg_b32` cycles at single-WGP `1600 MHz` FCLK + `cu_busy_cycles` consistency check). `0` residuals.
- `issue-scale`: SALU/branch/arbitration/clauses/priority/sleep/`depctr`/L0I. `5` documented deferred residuals (`fp3072-pf0-0x11` and `fp65536-pf{0,1,2,3}-0xff`).
- `wmma-hazard`: `26` cases covering shared VALU/WMMA FIFO, `s_delay_alu`, and VGPR-port arbitration. `0` residuals.
- `vmem-burst`: `43` cases covering VMEM burst ports, store bus, and `VMemMetrics.*`. `0` residuals.
- `load-wmma`: `87` cases and `35` optimization rankings with per-counter wait/bus/LDS/cache gates (`1` bounded L0V-ring dephase VMVS phase-lock allowance, `SQ_BUSY` `+0.20%`).
- `cache-hierarchy-bw`: `79` cases and `9` invariants (Studies 1-4, 2D tile reuse, `2500 MHz` warm MALL, zero-RFO partial-line stores). `5` bounded store/copy/single-slice-ack residuals (`<= 14%`).
- `launch-epilogue-valu`: `219` cases (Studies 1-4 including Study 4C SMEM `s_clause`, Study 4D barrier + `buffer_gl0_inv`, `SQ_BUSY_CYCLES`, `unaligned_stall`, and `delay_alu_wait` PMC checks). `20` bounded residuals (`0` on Studies 2A BUSY, 4B, 4C, 4D).
- `mm-fp16`: `17` representative Feather FP16 matmul cases (small-M, tile/`unroll_k`, `a_wsgr`/`b_prefetch`/`bias`/ragged toggles, `1500`/`2500 MHz` multi-clock scaling, exact instruction/L0V/LDS/bus counts, `GL2` hits/misses, wait breakdowns, and `8/8` optimization rankings; see `docs/gfx1151/mm-fp16-validation.md`). Skipped automatically under `--probes all` when `~/feather-ops` is absent unless `MGPUSIM_MM_FP16_HSACO` is set.
- `attn-pipe`: `93` cases, `40` exact LDS/VMEM PMC checks, and `12` directional/structural invariants across Studies 1-4 (`TRANS32 <-> BF16 WMMA`, softmax VALU + `v_readlane` `VA_SDST`, duplicated half-wave LDS + counted `lgkmcnt`, `global_store_d16_hi_b16` at `1500`/`2500 MHz`; see `docs/gfx1151/attn-pipe-probe.md`). `4` documented bounded residuals (`s2_m01_0x01`, `s4_1500_m05_g20_0xff`, `s4_1500_m07_0xff`, `s4_1500_m07_g20_0xff`).

Any failure outside the explicitly tracked residuals exits nonzero. When recalibrating a probe on hardware, update its manifest/reference JSON together and rerun the central runner.
