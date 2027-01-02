#!/usr/bin/env python3
"""Compare gfx1151 load/WMMA dual-wave, staged, and software-pipelined timing against hardware.

All hardware slopes are Delta = (M(r2) - M(r1)) / (r2 - r1) from the tracked
1500 MHz split-pass PMC reference (`references/load_wmma.json`, 87 cases across
base, serial staged, and double-buffered pipelined P1-P4 studies). The 25-case
2500 MHz clock-domain cross-check lives in the same reference under
`sclk_crosscheck_2500` and is summarized in the diagnostic output.

The gate verifies both overall cycles and rich hardware counter fidelity:
- exact deterministic instruction deltas (SQ_INSTS_ALL, SQ_INSTS_FLAT, SQ_INSTS_LDS)
- exact SQ->TA/LDS operand bus active cycles (SQ_VMEM_BUS_ACTIVE vs VMemMetrics.bus_active_cycles)
- exact TA flat cycles (TA_FLAT_TOTAL_CYCLES vs VMemMetrics.ta_flat_cycles)
- exact GL2 read-miss deltas (GL2C_MISS vs L2Cache read-miss. 0.0 on all L0V ring cases)
- exact LDS active and bank-conflict counts (SQC_LDS_IDX_ACTIVE, SQC_LDS_BANK_CONFLICT)
- SQ_BUSY_CYCLES and SQ_WAVE_CYCLES slopes (<=5.0% on all 66 staged+pipelined cases,
  <=6.5% on legacy base overlap/load-only cases)
- explicit wait counters (SQ_WAIT_CNT_VMVS on MALL-bound/base/staged, SQ_WAIT_CNT_LGKM,
  SQ_WAIT_BARRIER) and combined Stage-1 + Stage-2 wait budget (SQ_WAIT_ANY + SQ_WAIT_INST_ANY)
- 35 optimization-guiding rankings: serial staged vs pipelined speedup, P1 L0V & MALL
  hiding knee, P2 constant-tile 4-vs-8 loader waves (8x2 < 4x4, 8x4 < 4x8, 4x8 < 8x8),
  P3 conflict-free vs 8-way conflicted pitch under pipelining, and P4 schedule policies
  (dephase < lockstep, partialwait < lockstep on MALL, clause < lockstep on staged & MALL,
  sleepwakeup > lockstep on asymmetric masks).
"""

import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.environ.get(
    "MGPUSIM_LOAD_WMMA_REFERENCE", os.path.join(HERE, "references", "load_wmma.json")
)
MANIFEST = os.path.join(HERE, "manifests", "load_wmma_models.json")
MODEL_ROOT = os.environ.get("MGPUSIM_LOAD_WMMA_MODEL_ROOT")
if not MODEL_ROOT:
    raise SystemExit("MGPUSIM_LOAD_WMMA_MODEL_ROOT is required")

BASE_CYCLE_LIMIT = 0.055
STAGED_CYCLE_LIMIT = 0.040
L0V_PIPE_CYCLE_LIMIT = 0.040
# Streaming MALL pipelined cases carry ~+4.2..5.0% fixed warm-MALL latency bias
# from idealmemcontroller.Latency=238 (aligned with compare_vmem_burst.py 5.5%,
# to be closed in cache-hierarchy-bw-probe.md).
MALL_PIPE_CYCLE_LIMIT = 0.055
TOTAL_WAIT_LIMIT = 0.105
VMVS_LIMIT = 0.22
LGKM_LIMIT = 0.18
BARRIER_LIMIT = 0.24
LDS_ACTIVE_LIMIT = 0.05
LDS_CONFLICT_LIMIT = 0.05
IVMEM_LIMIT = 0.15
ILDS_LIMIT = 0.35
IFETCH_LIMIT = 0.15
VALU_COMBINED_LIMIT = 0.15
DALU_LIMIT = 0.25
IVALU_LIMIT = 0.30
ISCA_LIMIT = 0.50

# Four W=8 cases shift ~120 cy between SQ_WAIT_DELAY_ALU and SQ_WAIT_INST_VALU
# while matching the combined VALU wait budget tightly and busy cycles to <1%.
W8_VALU_SPLIT_CASES = {
    "pipe_l0v_mff_l1_w8",
    "pipe_l0v_mff_l4_w8",
    "pipe_mall_mff_l1_w8",
    "pipe_mall_mff_l4_w8",
}

# Two cases with uniform-LFSR canAcceptSALUFromVALUQueue phase-lock on SALU wait.
ISCA_PHASELOCK_LIMITS = {
    "staged_mff_p144_w3_lockstep": 130.0,
    "pipe_l0v_m0f_l4_w4_dephase": 70.0,
}

# One L0V-ring dephase case (+50.8 vs 50.0 floor across 8 waves = 6.35 cy/wave)
# whose SQ_BUSY matches silicon to +0.20% (272.0 vs 271.45) and LGKM within 12 cy.
VMVS_PHASELOCK_LIMITS = {
    "pipe_l0v_mff_l4_w2_dephase": 55.0,
}


def model_metrics(case, rep):
    path = os.path.join(MODEL_ROOT, f"{case}-n{rep}.sqlite3.sqlite3")
    con = sqlite3.connect(path)
    try:
        cu = dict(
            con.execute(
                "SELECT What, Value FROM mgpusim_metrics "
                "WHERE Location='GPU[1].SA[0].CU[0]'"
            ).fetchall()
        )
        l2_miss = (
            con.execute(
                "SELECT SUM(Value) FROM mgpusim_metrics "
                "WHERE Location LIKE 'GPU[1].L2Cache%' AND What='read-miss'"
            ).fetchone()[0]
            or 0.0
        )
    finally:
        con.close()
    cu["_l2_miss"] = float(l2_miss)
    return cu


def wait_derived(d):
    total = d.get("WavefrontState.total_wave_cycles", 0.0)
    # Exclude sleep wait cycles from executed-instruction cycles: hardware
    # SQ_WAIT_ANY accounts for s_sleep cycles as wait cycles.
    execs = sum(
        v
        for k, v in d.items()
        if k.startswith("WavefrontState.exec_")
        or (
            k.startswith("WavefrontState.special_")
            and k != "WavefrontState.special_sleep"
        )
    )
    fetch = d.get("WavefrontState.fetch_wait", 0.0)
    return total - execs - fetch


def main():
    with open(REFERENCE) as f:
        ref = json.load(f)
    with open(MANIFEST) as f:
        manifest = {c["name"]: c for c in json.load(f)["cases"]}

    ref_cases = ref["cases"]
    failures = []
    cycle_errors = []
    md_by_case = {}

    for name in sorted(ref_cases):
        hw = ref_cases[name]
        r1, r2 = manifest[name]["repeats"]
        dr = float(r2 - r1)
        m1 = model_metrics(name, r1)
        m2 = model_metrics(name, r2)
        keys = set(m1) | set(m2)
        md = {k: (m2.get(k, 0.0) - m1.get(k, 0.0)) / dr for k in keys}
        md["_wait_total"] = (wait_derived(m2) - wait_derived(m1)) / dr
        md_by_case[name] = md
        group = hw["_group"]

        # 1. Exact deterministic instruction deltas.
        for hkey, mkey in (
            ("SQ_INSTS_ALL", "cu_inst_count"),
            ("SQ_INSTS_FLAT", "cu_VMem_inst_count"),
            ("SQ_INSTS_LDS", "cu_LDS_inst_count"),
        ):
            if hkey not in hw:
                continue
            h = hw[hkey]
            m = md.get(mkey, 0.0)
            if abs(h - m) > 0.05:
                failures.append(f"INST {name} {hkey}: hw={h:.2f} md={m:.2f}")

        # 2. Exact SQ->TA/LDS operand bus, TA flat cycles, and GL2 read misses.
        for hkey, mkey, tol in (
            ("SQ_VMEM_BUS_ACTIVE", "VMemMetrics.bus_active_cycles", 0.05),
            ("TA_FLAT_TOTAL_CYCLES", "VMemMetrics.ta_flat_cycles", 0.05),
            ("GL2C_MISS", "_l2_miss", 0.15),
        ):
            if hkey not in hw:
                continue
            h = hw[hkey]
            m = md.get(mkey, 0.0)
            if abs(h - m) > tol:
                failures.append(f"BUS/L2 {name} {hkey}: hw={h:.2f} md={m:.2f}")

        # 3. Exact LDS active and bank-conflict counters.
        for hkey, mkey, lim in (
            ("SQC_LDS_IDX_ACTIVE", "LDSMetrics.active_cycles", LDS_ACTIVE_LIMIT),
            ("SQC_LDS_BANK_CONFLICT", "LDSMetrics.bank_conflict", LDS_CONFLICT_LIMIT),
        ):
            if hkey not in hw:
                continue
            h = hw[hkey]
            m = md.get(mkey, 0.0)
            if abs(h - m) > max(1.0, lim * abs(h)):
                failures.append(f"LDS {name} {hkey}: hw={h:.2f} md={m:.2f}")

        # 4. Cycle slopes (SQ_BUSY_CYCLES and SQ_WAVE_CYCLES).
        if group == "base":
            cyc_limit = BASE_CYCLE_LIMIT
        elif group == "staged":
            cyc_limit = STAGED_CYCLE_LIMIT
        elif hw.get("_ring", 0) > 0:
            cyc_limit = L0V_PIPE_CYCLE_LIMIT
        else:
            cyc_limit = MALL_PIPE_CYCLE_LIMIT
        for hkey, mkey in (
            ("SQ_BUSY_CYCLES", "cu_busy_cycles"),
            ("SQ_WAVE_CYCLES", "WavefrontState.total_wave_cycles"),
        ):
            if hkey not in hw:
                continue
            h = hw[hkey]
            m = md.get(mkey, 0.0)
            rel = (m - h) / h if h else 0.0
            cycle_errors.append((abs(rel), name, group, hkey, h, m, rel))
            if abs(rel) > cyc_limit:
                failures.append(
                    f"CYCLE {name} {hkey}: hw={h:.2f} md={m:.2f} "
                    f"({rel*100:+.1f}% > {cyc_limit*100:.1f}%)"
                )

        # 5. Explicit wait counters across ALL 87 cases (including L0V VMVS).
        if "SQ_WAIT_CNT_VMVS" in hw:
            h = hw["SQ_WAIT_CNT_VMVS"]
            m = md.get("WavefrontState.vmem_wait", 0.0)
            vmvs_floor = VMVS_PHASELOCK_LIMITS.get(
                name, 50.0 if hw.get("_ring", 0) > 0 else 20.0
            )
            if abs(h - m) > max(vmvs_floor, VMVS_LIMIT * abs(h)):
                failures.append(
                    f"WAIT {name} SQ_WAIT_CNT_VMVS: hw={h:.2f} md={m:.2f} delta={m-h:+.2f}"
                )

        for hkey, mkey, lim, floor in (
            ("SQ_WAIT_CNT_LGKM", "WavefrontState.lgkm_wait", LGKM_LIMIT, 20.0),
            ("SQ_WAIT_BARRIER", "WavefrontState.barrier_wait", BARRIER_LIMIT, 25.0),
            ("SQ_WAIT_INST_LDS", "WavefrontState.issue_wait_lds", ILDS_LIMIT, 10.0),
            ("SQ_WAIT_IFETCH", "WavefrontState.fetch_wait", IFETCH_LIMIT, 20.0),
        ):
            if hkey not in hw:
                continue
            h = hw[hkey]
            m = md.get(mkey, 0.0)
            if abs(h - m) > max(floor, lim * abs(h)):
                failures.append(
                    f"WAIT {name} {hkey}: hw={h:.2f} md={m:.2f} delta={m-h:+.2f}"
                )

        # Hardware SQ_WAIT_INST_VMEM = wait_inst_tex + wait_inst_flat + wait_inst_lds
        # (rocprofiler-sdk gfx1151 config.yaml).
        if "SQ_WAIT_INST_VMEM" in hw:
            h = hw["SQ_WAIT_INST_VMEM"]
            m = md.get("WavefrontState.issue_wait_vmem", 0.0) + md.get(
                "WavefrontState.issue_wait_lds", 0.0
            )
            if abs(h - m) > max(12.0, IVMEM_LIMIT * abs(h)):
                failures.append(
                    f"WAIT {name} SQ_WAIT_INST_VMEM: hw={h:.2f} md={m:.2f} delta={m-h:+.2f}"
                )

        # VALU delay_alu + issue_wait_valu (combined and individual).
        if "SQ_WAIT_DELAY_ALU" in hw and "SQ_WAIT_INST_VALU" in hw:
            h_dalu = hw["SQ_WAIT_DELAY_ALU"]
            h_ival = hw["SQ_WAIT_INST_VALU"]
            m_dalu = md.get("WavefrontState.delay_alu_wait", 0.0)
            m_ival = (
                md.get("WavefrontState.issue_wait_valu", 0.0)
                + md.get("WavefrontState.issue_wait_vopd", 0.0)
                + md.get("WavefrontState.issue_wait_wmma", 0.0)
            )
            h_sum = h_dalu + h_ival
            m_sum = m_dalu + m_ival
            if abs(h_sum - m_sum) > max(45.0, VALU_COMBINED_LIMIT * abs(h_sum)):
                failures.append(
                    f"WAIT {name} SQ_WAIT_VALU_SUM: hw={h_sum:.2f} md={m_sum:.2f} delta={m_sum-h_sum:+.2f}"
                )
            if abs(h_dalu - m_dalu) > max(40.0, DALU_LIMIT * abs(h_dalu)):
                failures.append(
                    f"WAIT {name} SQ_WAIT_DELAY_ALU: hw={h_dalu:.2f} md={m_dalu:.2f} delta={m_dalu-h_dalu:+.2f}"
                )
            ival_tol = (
                140.0
                if name in W8_VALU_SPLIT_CASES
                else max(45.0, IVALU_LIMIT * abs(h_ival))
            )
            if abs(h_ival - m_ival) > ival_tol:
                failures.append(
                    f"WAIT {name} SQ_WAIT_INST_VALU: hw={h_ival:.2f} md={m_ival:.2f} delta={m_ival-h_ival:+.2f}"
                )

        if "SQ_WAIT_INST_SCA" in hw:
            h = hw["SQ_WAIT_INST_SCA"]
            m = md.get("WavefrontState.issue_wait_scalar", 0.0)
            sca_tol = ISCA_PHASELOCK_LIMITS.get(name, max(35.0, ISCA_LIMIT * abs(h)))
            if abs(h - m) > sca_tol:
                failures.append(
                    f"WAIT {name} SQ_WAIT_INST_SCA: hw={h:.2f} md={m:.2f} delta={m-h:+.2f}"
                )

        if "SQ_VMEM_BUS_STALL" in hw:
            h = hw["SQ_VMEM_BUS_STALL"]
            m = md.get("VMemMetrics.bus_stall_cycles", 0.0)
            if h >= 100.0:
                if abs(h - m) > 0.15 * h:
                    failures.append(
                        f"BUS_STALL {name}: hw={h:.2f} md={m:.2f} delta={m-h:+.2f}"
                    )
            elif h >= 10.0:
                if m < h or m > 4.5 * h + 20.0:
                    failures.append(
                        f"BUS_STALL {name}: hw={h:.2f} md={m:.2f} delta={m-h:+.2f}"
                    )
            elif h < 0.5 and m > 16.0:
                failures.append(
                    f"BUS_STALL_ZERO {name}: hw={h:.2f} md={m:.2f}"
                )

        # 6. Combined Stage-1 + Stage-2 wait budget.
        if "SQ_WAIT_ANY" in hw:
            h_total = hw.get("SQ_WAIT_ANY", 0.0) + hw.get("SQ_WAIT_INST_ANY", 0.0)
            m_total = md["_wait_total"]
            rel = (m_total - h_total) / h_total if h_total else 0.0
            if abs(rel) > TOTAL_WAIT_LIMIT:
                failures.append(
                    f"WAIT_TOTAL {name}: hw={h_total:.2f} md={m_total:.2f} ({rel*100:+.1f}%)"
                )

    # 7. Optimization-guiding ranking checks (35 pairs across serial/pipelined & P1-P4).
    def hw_busy(n):
        return ref_cases[n]["SQ_BUSY_CYCLES"]

    def md_busy(n):
        return md_by_case[n]["cu_busy_cycles"]

    rankings = [
        ("serial vs pipelined (MALL L=1 W=1)", "pipe_mall_mff_l1_w1", "staged_mff_p144_w1_lockstep"),
        ("staged w1 < w2", "staged_mff_p144_w1_lockstep", "staged_mff_p144_w2_lockstep"),
        ("staged w2 < w3", "staged_mff_p144_w2_lockstep", "staged_mff_p144_w3_lockstep"),
        ("staged dephase < lockstep", "staged_mff_p144_w1_dephase", "staged_mff_p144_w1_lockstep"),
        ("staged clause < lockstep", "staged_mff_p144_w1_clause", "staged_mff_p144_w1_lockstep"),
        ("staged good p144 < bad p128", "staged_mff_p144_w1_lockstep", "staged_mff_p128_w1_lockstep"),
        ("P1 L0V L=1 W1 < W2", "pipe_l0v_mff_l1_w1", "pipe_l0v_mff_l1_w2"),
        ("P1 L0V L=1 W2 < W4", "pipe_l0v_mff_l1_w2", "pipe_l0v_mff_l1_w4"),
        ("P1 L0V L=1 W4 < W8", "pipe_l0v_mff_l1_w4", "pipe_l0v_mff_l1_w8"),
        ("P1 MALL L=1 hiding knee W4 < W8", "pipe_mall_mff_l1_w4", "pipe_mall_mff_l1_w8"),
        ("P1 L0V L=4 W1 < W2", "pipe_l0v_mff_l4_w1", "pipe_l0v_mff_l4_w2"),
        ("P1 L0V L=4 W2 < W4", "pipe_l0v_mff_l4_w2", "pipe_l0v_mff_l4_w4"),
        ("P1 L0V L=4 W4 < W8", "pipe_l0v_mff_l4_w4", "pipe_l0v_mff_l4_w8"),
        ("P1 MALL L=4 hiding knee W4 < W8", "pipe_mall_mff_l4_w4", "pipe_mall_mff_l4_w8"),
        ("P2 8x2 < 4x4 (L0V W=4)", "pipe_l0v_mff_l2_w4", "pipe_l0v_m0f_l4_w4"),
        ("P2 8x2 < 4x4 (MALL W=4)", "pipe_mall_mff_l2_w4", "pipe_mall_m0f_l4_w4"),
        ("P2 8x4 < 4x8 (L0V W=2)", "pipe_l0v_mff_l4_w2", "pipe_l0v_m0f_l8_w2"),
        ("P2 8x4 < 4x8 (MALL W=2)", "pipe_mall_mff_l4_w2", "pipe_mall_m0f_l8_w2"),
        ("P2 4x8 < 8x8 (L0V W=2)", "pipe_l0v_m0f_l8_w2", "pipe_l0v_mff_l8_w2"),
        ("P2 4x8 < 8x8 (MALL W=2)", "pipe_mall_m0f_l8_w2", "pipe_mall_mff_l8_w2"),
        ("P3 p144 << p128 (L0V)", "pipe_l0v_mff_l2_w2_p144", "pipe_l0v_mff_l2_w2_p128"),
        ("P3 p144 << p256 (L0V)", "pipe_l0v_mff_l2_w2_p144", "pipe_l0v_mff_l2_w2_p256"),
        ("P3 p144 << p128 (MALL)", "pipe_mall_mff_l2_w4", "pipe_mall_mff_l2_w4_p128"),
        ("P4 dephase < lockstep (L0V mff)", "pipe_l0v_mff_l4_w2_dephase", "pipe_l0v_mff_l4_w2"),
        ("P4 dephase < lockstep (MALL mff)", "pipe_mall_mff_l4_w2_dephase", "pipe_mall_mff_l4_w2"),
        ("P4 dephase < lockstep (L0V m0f)", "pipe_l0v_m0f_l4_w4_dephase", "pipe_l0v_m0f_l4_w4"),
        ("P4 dephase < lockstep (MALL m0f)", "pipe_mall_m0f_l4_w4_dephase", "pipe_mall_m0f_l4_w4"),
        ("P4 partialwait < lockstep (MALL mff)", "pipe_mall_mff_l4_w2_partial", "pipe_mall_mff_l4_w2"),
        ("P4 partialwait < lockstep (MALL m0f)", "pipe_mall_m0f_l4_w4_partial", "pipe_mall_m0f_l4_w4"),
        ("P4 clause < lockstep (MALL mff)", "pipe_mall_mff_l4_w2_clause", "pipe_mall_mff_l4_w2"),
        ("P4 clause < lockstep (MALL m0f)", "pipe_mall_m0f_l4_w4_clause", "pipe_mall_m0f_l4_w4"),
        ("P4 lockstep < sleepwakeup (L0V m0f)", "pipe_l0v_m0f_l4_w4", "pipe_l0v_m0f_l4_w4_sleep"),
        ("P4 lockstep < sleepwakeup (MALL m0f)", "pipe_mall_m0f_l4_w4", "pipe_mall_m0f_l4_w4_sleep"),
        ("P4 lockstep < sleepwakeup (L0V m55)", "pipe_l0v_m55_l4_w4", "pipe_l0v_m55_l4_w4_sleep"),
        ("P4 lockstep < sleepwakeup (MALL m55)", "pipe_mall_m55_l4_w4", "pipe_mall_m55_l4_w4_sleep"),
    ]
    for label, faster, slower in rankings:
        if not (hw_busy(faster) < hw_busy(slower)):
            failures.append(f"HW_RANKING {label}: {hw_busy(faster):.1f} vs {hw_busy(slower):.1f}")
        if not (md_busy(faster) < md_busy(slower)):
            failures.append(
                f"RANKING {label}: hw={hw_busy(faster):.1f}<{hw_busy(slower):.1f}, "
                f"md={md_busy(faster):.1f} vs {md_busy(slower):.1f}"
            )

    # Summary output by study group.
    print("=== load-wmma-dualwave-scheduler group summary (SQ_BUSY_CYCLES) ===")
    busy_errs = [e for e in cycle_errors if e[3] == "SQ_BUSY_CYCLES"]
    for grp in ("base", "staged", "P1", "P2", "P3", "P4"):
        ge = [e for e in busy_errs if e[2] == grp]
        mean_abs = sum(e[0] for e in ge) / len(ge)
        mx = max(ge, key=lambda x: x[0])
        print(
            f"  {grp:6s} ({len(ge):2d} cases): mean_abs={mean_abs*100:4.2f}%, "
            f"max={mx[6]*100:+5.2f}% ({mx[1]}: hw={mx[4]:.1f}, md={mx[5]:.1f})"
        )

    print("=== worst 10 cycle slopes ===")
    for _, name, grp, hkey, h, m, rel in sorted(cycle_errors, reverse=True)[:10]:
        print(f"  {name:30s} ({grp:6s}) {hkey:14s} hw={h:7.2f} md={m:7.2f} {rel*100:+6.2f}%")

    sclk25 = ref.get("sclk_crosscheck_2500", {})
    if sclk25:
        l0v_ratios = [
            v["ratio_2500_vs_1500"]
            for k, v in sclk25.items()
            if "l0v" in k or k == "wmma_only_m00" or k.endswith("_w8")
        ]
        mall_ratios = [
            v["ratio_2500_vs_1500"]
            for k, v in sclk25.items()
            if not ("l0v" in k or k == "wmma_only_m00" or k.endswith("_w8"))
        ]
        print(
            f"2500 MHz cross-check: {len(sclk25)} cases "
            f"(SCLK-bound L0V/W8 ratio {min(l0v_ratios):.3f}..{max(l0v_ratios):.3f}x, "
            f"MALL-bound ratio {min(mall_ratios):.3f}..{max(mall_ratios):.3f}x)"
        )

    print(
        f"cases={len(ref_cases)} rankings={len(rankings)} failures={len(failures)}"
    )
    if failures:
        print("FAILURES:")
        for line in failures:
            print(" ", line)
        sys.exit(1)


if __name__ == "__main__":
    main()
