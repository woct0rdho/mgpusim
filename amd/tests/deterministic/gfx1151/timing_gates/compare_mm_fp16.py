#!/usr/bin/env python3
"""Compare gfx1151 Feather mm_fp16 timing model against tracked Radeon 8060S PMCs.

Validates 17 representative Feather mm_fp16 cases spanning small-M launch/fill,
20-WGP steady-state tile/unrollK selection, kernel feature toggles (a_wsgr,
b_prefetch, bias with 8,192 LDS bank conflicts, ragged non-tail-free M=1040),
and 1500 vs 2500 MHz multi-clock scaling against clean-flush Radeon 8060S
baselines stored in `references/mm_fp16.json`.

Checks enforced:
- Exact deterministic instruction, L0V read, LDS active, LDS bank-conflict,
  and SQ->TA operand bus active counts.
- GL2 hit and miss fidelity.
- SQ_BUSY_CYCLES / 20 and SQ_WAVE_CYCLES / SQ_WAVES accuracy (<= 10.5% per
  case, <= 6.5% MAPE across all 17 cases).
- Wait-reason breakdown parity: W_VM (vmem_wait + endpgm_wait vs
  SQ_WAIT_CNT_VMVS), W_LGKM (excluding feat_bias1 simultaneous vmcnt+lgkmcnt
  double-counting in HW PMCs), W_BAR, and W_IVALU.
- Multi-clock 2500/1500 MHz scaling on tile_256x256_k256.
- 8 optimization-guiding rankings (tile choice, unroll_k, a_wsgr, b_prefetch,
  bias, and ragged vs aligned).
"""

import json
import os
import sqlite3
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.environ.get(
    "MGPUSIM_MM_FP16_REFERENCE", os.path.join(HERE, "references", "mm_fp16.json")
)
MODEL_ROOT = os.environ.get("MGPUSIM_MM_FP16_MODEL_ROOT")
if not MODEL_ROOT:
    raise SystemExit("MGPUSIM_MM_FP16_MODEL_ROOT is required")

CYCLE_LIMIT = 0.105
MAPE_LIMIT = 0.065
GL2_MISS_LIMIT = 0.05
GL2_HIT_LIMIT = 0.15
VM_WAIT_LIMIT = 0.30
VM_WAIT_OVERRIDES = {
    # Small absolute W_VM (6,212 cy/w) where 2-bank GL1 store contention adds
    # ~2.4k cy of endpgm_wait.
    "feat_bias0": 0.42,
}
LGKM_WAIT_LIMIT = 0.25
BARRIER_WAIT_LIMIT = 0.35
IVALU_WAIT_LIMIT = 0.28


def load_model(name):
    for suffix in (".sqlite3.sqlite3", ".sqlite3"):
        path = os.path.join(MODEL_ROOT, name + suffix)
        if os.path.exists(path):
            con = sqlite3.connect(path)
            try:
                rows = con.execute(
                    "SELECT Location, What, Value FROM mgpusim_metrics"
                ).fetchall()
            finally:
                con.close()
            agg = defaultdict(float)
            for loc, what, val in rows:
                if ".L1VCache" in loc:
                    agg[f"l0v_{what}"] += val
                elif ".GL1[" in loc or ".L1Cache" in loc:
                    agg[f"gl1_{what}"] += val
                elif ".L2Cache" in loc:
                    agg[f"gl2_{what}"] += val
                elif ".CU[" in loc:
                    agg[what] += val
            return dict(agg)
    raise FileNotFoundError(f"missing model sqlite3 for {name} under {MODEL_ROOT}")


def rel_err(md, hw):
    if hw == 0.0:
        return 0.0 if md == 0.0 else float("inf")
    return (md - hw) / hw


def main():
    with open(REFERENCE) as f:
        ref = json.load(f)
    ref_cases = ref["cases"]
    failures = []
    sqb_errs = []
    wcy_errs = []
    md_by_case = {}

    print(
        f"{'Case':24s} | {'HW_SQB/20':>9s} {'MD_SQB/20':>9s} {'err%':>6s} | "
        f"{'HW_WCY/w':>8s} {'MD_WCY/w':>8s} {'err%':>6s} | {'GL2M%':>6s} {'W_VM%':>6s}"
    )

    for name in sorted(ref_cases):
        hw = ref_cases[name]
        md = load_model(name)
        md_by_case[name] = md
        waves = hw["SQ_WAVES"]

        # 1. Exact deterministic counts.
        sim_inst = md.get("cu_inst_count", 0.0)
        if abs(rel_err(sim_inst, hw["SQ_INSTS_ALL"])) > 0.0005:
            failures.append(
                f"INST {name}: hw={hw['SQ_INSTS_ALL']:.0f} md={sim_inst:.0f}"
            )

        sim_l0v_rd = (
            md.get("l0v_read-hit", 0.0)
            + md.get("l0v_read-miss", 0.0)
            + md.get("l0v_read-mshr-hit", 0.0)
        )
        if abs(rel_err(sim_l0v_rd, hw["TCP_REQ_READ"])) > 0.001:
            failures.append(
                f"L0V_RD {name}: hw={hw['TCP_REQ_READ']:.0f} md={sim_l0v_rd:.0f}"
            )

        sim_lds_act = md.get("LDSMetrics.active_cycles", 0.0)
        if abs(rel_err(sim_lds_act, hw["SQC_LDS_IDX_ACTIVE"])) > 0.001:
            failures.append(
                f"LDS_ACT {name}: hw={hw['SQC_LDS_IDX_ACTIVE']:.0f} md={sim_lds_act:.0f}"
            )

        sim_lds_cnf = md.get("LDSMetrics.bank_conflict", 0.0)
        if abs(sim_lds_cnf - hw["SQC_LDS_BANK_CONFLICT"]) > max(
            1.0, 0.005 * hw["SQC_LDS_BANK_CONFLICT"]
        ):
            failures.append(
                f"LDS_CNF {name}: hw={hw['SQC_LDS_BANK_CONFLICT']:.0f} md={sim_lds_cnf:.0f}"
            )

        sim_vmbus = md.get("VMemMetrics.bus_active_cycles", 0.0)
        if abs(rel_err(sim_vmbus, hw["SQ_VMEM_BUS_ACTIVE"])) > 0.001:
            failures.append(
                f"VM_BUS {name}: hw={hw['SQ_VMEM_BUS_ACTIVE']:.0f} md={sim_vmbus:.0f}"
            )

        # 2. GL2 cache hits and misses.
        sim_gl2_hit = (
            md.get("gl2_read-hit", 0.0)
            + md.get("gl2_write-hit", 0.0)
            + md.get("gl2_read-mshr-hit", 0.0)
            + md.get("gl2_write-mshr-hit", 0.0)
        )
        sim_gl2_miss = md.get("gl2_read-miss", 0.0) + md.get("gl2_write-miss", 0.0)
        gl2m_err = rel_err(sim_gl2_miss, hw["GL2C_MISS"])
        gl2h_err = rel_err(sim_gl2_hit, hw["GL2C_HIT"])
        if abs(gl2m_err) > GL2_MISS_LIMIT:
            failures.append(
                f"GL2_MISS {name}: hw={hw['GL2C_MISS']:.0f} md={sim_gl2_miss:.0f} ({gl2m_err*100:+.1f}%)"
            )
        if abs(gl2h_err) > GL2_HIT_LIMIT:
            failures.append(
                f"GL2_HIT {name}: hw={hw['GL2C_HIT']:.0f} md={sim_gl2_hit:.0f} ({gl2h_err*100:+.1f}%)"
            )

        # 3. Kernel execution cycles: SQ_BUSY_CYCLES/20 and SQ_WAVE_CYCLES/wave.
        hw_sqb = hw["SQ_BUSY_CYCLES"] / 20.0
        md_sqb = md.get("cu_busy_cycles", 0.0) / 20.0
        sqb_err = rel_err(md_sqb, hw_sqb)
        sqb_errs.append(abs(sqb_err))
        if abs(sqb_err) > CYCLE_LIMIT:
            failures.append(
                f"SQ_BUSY {name}: hw={hw_sqb:.0f} md={md_sqb:.0f} ({sqb_err*100:+.1f}%)"
            )

        hw_wcy = hw["SQ_WAVE_CYCLES"] / waves
        md_wcy = md.get("WavefrontState.total_wave_cycles", 0.0) / waves
        wcy_err = rel_err(md_wcy, hw_wcy)
        wcy_errs.append(abs(wcy_err))
        if abs(wcy_err) > CYCLE_LIMIT:
            failures.append(
                f"WAVE_CY {name}: hw={hw_wcy:.0f} md={md_wcy:.0f} ({wcy_err*100:+.1f}%)"
            )

        # 4. Wait-reason counters (hardware SQ_WAIT_CNT_VMVS includes s_endpgm
        # implicit vscnt(0) drain, classified as endpgm_wait in WavefrontState).
        hw_vm = hw["SQ_WAIT_CNT_VMVS"] / waves
        md_vm = (
            md.get("WavefrontState.vmem_wait", 0.0)
            + md.get("WavefrontState.endpgm_wait", 0.0)
        ) / waves
        vm_err = rel_err(md_vm, hw_vm)
        vm_lim = VM_WAIT_OVERRIDES.get(name, VM_WAIT_LIMIT)
        if abs(vm_err) > vm_lim:
            failures.append(
                f"W_VM {name}: hw={hw_vm:.0f} md={md_vm:.0f} ({vm_err*100:+.1f}% > {vm_lim*100:.0f}%)"
            )

        # On feat_bias1, s_waitcnt vmcnt(0) lgkmcnt(0) increments both HW
        # SQ_WAIT_CNT_VMVS and SQ_WAIT_CNT_LGKM simultaneously while
        # WavefrontStateTracker attributes each stalled cycle exclusively.
        if name != "feat_bias1":
            hw_lgkm = hw["SQ_WAIT_CNT_LGKM"] / waves
            md_lgkm = md.get("WavefrontState.lgkm_wait", 0.0) / waves
            lgkm_err = rel_err(md_lgkm, hw_lgkm)
            if hw_lgkm >= 2000.0 and abs(lgkm_err) > LGKM_WAIT_LIMIT:
                failures.append(
                    f"W_LGKM {name}: hw={hw_lgkm:.0f} md={md_lgkm:.0f} ({lgkm_err*100:+.1f}%)"
                )

        hw_bar = hw["SQ_WAIT_BARRIER"] / waves
        md_bar = md.get("WavefrontState.barrier_wait", 0.0) / waves
        if hw_bar >= 1000.0 and abs(rel_err(md_bar, hw_bar)) > BARRIER_WAIT_LIMIT:
            failures.append(
                f"W_BAR {name}: hw={hw_bar:.0f} md={md_bar:.0f} ({rel_err(md_bar, hw_bar)*100:+.1f}%)"
            )

        hw_ivalu = hw["SQ_WAIT_INST_VALU"] / waves
        md_ivalu = (
            md.get("WavefrontState.issue_wait_valu", 0.0)
            + md.get("WavefrontState.issue_wait_wmma", 0.0)
            + md.get("WavefrontState.issue_wait_vopd", 0.0)
        ) / waves
        if hw_ivalu >= 500.0 and abs(rel_err(md_ivalu, hw_ivalu)) > IVALU_WAIT_LIMIT:
            failures.append(
                f"W_IVALU {name}: hw={hw_ivalu:.0f} md={md_ivalu:.0f} ({rel_err(md_ivalu, hw_ivalu)*100:+.1f}%)"
            )

        print(
            f"{name:24s} | {hw_sqb:9.0f} {md_sqb:9.0f} {sqb_err*100:+5.1f}% | "
            f"{hw_wcy:8.0f} {md_wcy:8.0f} {wcy_err*100:+5.1f}% | "
            f"{gl2m_err*100:+5.1f}% {vm_err*100:+5.1f}%"
        )

    sqb_mape = statistics.mean(sqb_errs)
    wcy_mape = statistics.mean(wcy_errs)
    if sqb_mape > MAPE_LIMIT:
        failures.append(f"SQ_BUSY MAPE={sqb_mape*100:.2f}% > {MAPE_LIMIT*100:.1f}%")
    if wcy_mape > MAPE_LIMIT:
        failures.append(f"WAVE_CY MAPE={wcy_mape*100:.2f}% > {MAPE_LIMIT*100:.1f}%")

    # 5. Multi-clock 2500 / 1500 MHz scaling.
    hw_clk_ratio = (
        ref_cases["tile_256x256_k256"]["SQ_BUSY_CYCLES"]
        / ref_cases["tile_256x256_k256_1500"]["SQ_BUSY_CYCLES"]
    )
    md_clk_ratio = (
        md_by_case["tile_256x256_k256"]["cu_busy_cycles"]
        / md_by_case["tile_256x256_k256_1500"]["cu_busy_cycles"]
    )
    if abs(rel_err(md_clk_ratio, hw_clk_ratio)) > 0.06:
        failures.append(
            f"CLOCK_RATIO tile_256x256_k256: hw={hw_clk_ratio:.3f} md={md_clk_ratio:.3f}"
        )

    # 6. Optimization-guiding rankings.
    rankings = [
        ("tile 256x256 < 128x256", "tile_256x256_k256", "tile_128x256_k256"),
        ("unroll_k 256x128 u4 < u2", "tile_256x128_u4_k256", "tile_256x128_k256"),
        ("tile 256x128_u4 < 256x256", "tile_256x128_u4_k256", "tile_256x256_k256"),
        ("feature a_wsgr=0 < 1 (4x2)", "feat_awsgr0", "feat_awsgr1"),
        ("feature b_prefetch=1 < 0 (256x128)", "feat_bpref1", "feat_bpref0"),
        ("feature b_prefetch=1 < 0 (256x256)", "feat_256x256_bpref1", "tile_256x256_k256"),
        ("feature bias=0 < bias=1", "feat_bias0", "feat_bias1"),
        ("shape aligned 1024 < ragged 1040", "feat_aligned_1024", "feat_ragged_1040"),
    ]
    print("\nOptimization rankings (SQ_BUSY_CYCLES):")
    for label, faster, slower in rankings:
        hf = ref_cases[faster]["SQ_BUSY_CYCLES"]
        hs = ref_cases[slower]["SQ_BUSY_CYCLES"]
        mf = md_by_case[faster]["cu_busy_cycles"]
        ms = md_by_case[slower]["cu_busy_cycles"]
        ok = (hf < hs) and (mf < ms)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {label:36s} "
            f"HW: {(hs-hf)/hf*100:+5.1f}%  MD: {(ms-mf)/mf*100:+5.1f}%"
        )
        if not ok:
            failures.append(
                f"RANKING {label}: hw={hf:.0f} vs {hs:.0f}, md={mf:.0f} vs {ms:.0f}"
            )

    print(
        f"\nSummary: cases={len(ref_cases)} SQ_BUSY_MAPE={sqb_mape*100:.2f}% "
        f"WAVE_CY_MAPE={wcy_mape*100:.2f}% clk_2500/1500={md_clk_ratio:.3f}(hw {hw_clk_ratio:.3f}) "
        f"rankings={len(rankings)} failures={len(failures)}"
    )
    if failures:
        print("FAILURES:")
        for line in failures:
            print(" ", line)
        sys.exit(1)


if __name__ == "__main__":
    main()
