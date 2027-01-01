#!/usr/bin/env python3
"""Compare gfx1151 wmma-hazard-and-vgpr-probe timing model against tracked hardware baselines."""

import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.environ.get(
    "MGPUSIM_WMMA_HAZARD_REFERENCE",
    os.path.join(HERE, "references", "wmma_hazard.json"),
)
MANIFEST = os.path.join(HERE, "manifests", "wmma_hazard_models.json")
MODEL_ROOT = os.environ.get("MGPUSIM_WMMA_HAZARD_MODEL_ROOT")
if not MODEL_ROOT:
    raise SystemExit("MGPUSIM_WMMA_HAZARD_MODEL_ROOT is required")

TIMER_RE = re.compile(r"model_wave(\d+):\s+timer_cycles=(\d+)")


def read_run(base_path):
    timers = {}
    with open(base_path + ".log") as f:
        for line in f:
            m = TIMER_RE.search(line)
            if m:
                timers[m.group(1)] = float(m.group(2))
    metrics = {}
    con = sqlite3.connect(base_path + ".sqlite3.sqlite3")
    try:
        for what, val in con.execute(
            "SELECT What, SUM(Value) FROM mgpusim_metrics GROUP BY What"
        ):
            metrics[what] = float(val)
    finally:
        con.close()
    return timers, metrics


def model_slope(name, repeats):
    r1, r2 = repeats
    t1, m1 = read_run(os.path.join(MODEL_ROOT, f"{name}-n{r1}"))
    t2, m2 = read_run(os.path.join(MODEL_ROOT, f"{name}-n{r2}"))
    dr = float(r2 - r1)
    timers = {
        w: (t2.get(w, 0.0) - t1.get(w, 0.0)) / dr for w in set(t1) | set(t2)
    }

    def dm(key):
        return (m2.get(key, 0.0) - m1.get(key, 0.0)) / dr

    valu_wait = (
        dm("WavefrontState.issue_wait_valu")
        + dm("WavefrontState.issue_wait_wmma")
        + dm("WavefrontState.issue_wait_vopd")
    )
    sca_wait = dm("WavefrontState.issue_wait_scalar")
    return {
        "timer": timers,
        "delay": dm("WavefrontState.delay_alu_wait"),
        "valu": valu_wait,
        "sca": sca_wait,
        "lgkm": dm("WavefrontState.lgkm_wait"),
        "vmem": dm("WavefrontState.vmem_wait"),
    }


def main():
    with open(REFERENCE) as f:
        ref_doc = json.load(f)
    with open(MANIFEST) as f:
        manifest = {c["name"]: c for c in json.load(f)["cases"]}

    cases = ref_doc["cases"]
    failures = []
    model_results = {}

    print("=== Study A: WMMA/VALU/SALU hazard & s_delay_alu attribution ===")
    print(
        f"{'case':26s} | {'t_hw':>6s} {'t_md':>6s} {'err':>6s} | "
        f"{'dly_h':>6s} {'dly_m':>6s} | {'val_h':>6s} {'val_m':>6s} | "
        f"{'sca_h':>6s} {'sca_m':>6s}"
    )
    for name, ref in cases.items():
        if ref["study"] != "A":
            continue
        md = model_slope(name, manifest[name]["repeats"])
        model_results[name] = md
        th = ref["timer"]["0"]
        tm = md["timer"].get("0", 0.0)
        rel = (tm - th) / th if th else 0.0
        hp = ref["pmc"]
        print(
            f"{name:26s} | {th:6.2f} {tm:6.2f} {rel:+5.1%} | "
            f"{hp['SQ_WAIT_DELAY_ALU']:6.2f} {md['delay']:6.2f} | "
            f"{hp['SQ_WAIT_INST_VALU']:6.2f} {md['valu']:6.2f} | "
            f"{hp['SQ_WAIT_INST_SCA']:6.2f} {md['sca']:6.2f}"
        )
        if abs(rel) > 0.05:
            failures.append(
                f"FAIL CYCLE {name}: hw={th:.2f} md={tm:.2f} ({rel:+.1%})"
            )
        # Wait-attribution gates catch regressions such as 4-entry WMMA FIFO,
        # missing SQ->SP SALU backpressure, or completion-based s_delay_alu.
        wait_tol = max(8.0, 0.12 * th)
        for label, hval, mval in (
            ("SQ_WAIT_DELAY_ALU", hp["SQ_WAIT_DELAY_ALU"], md["delay"]),
            ("SQ_WAIT_INST_VALU", hp["SQ_WAIT_INST_VALU"], md["valu"]),
            ("SQ_WAIT_INST_SCA", hp["SQ_WAIT_INST_SCA"], md["sca"]),
        ):
            if abs(mval - hval) > wait_tol:
                failures.append(
                    f"FAIL PMC {name} {label}: hw={hval:.2f} md={mval:.2f} "
                    f"(tol={wait_tol:.1f})"
                )

    print("\n=== Study B1: Same-SIMD WMMA vs LDS/VMEM VGPR-port arbitration ===")
    print(
        f"{'case':28s} | {'w0_hw':>7s} {'w0_md':>7s} {'err':>6s} | "
        f"{'peer_h':>7s} {'peer_m':>7s} | {'lgkm_h':>6s} {'lgkm_m':>6s}"
    )
    for name, ref in cases.items():
        if ref["study"] != "B1":
            continue
        md = model_slope(name, manifest[name]["repeats"])
        model_results[name] = md
        w0h = ref["timer"].get("0", 0.0)
        w0m = md["timer"].get("0", 0.0)
        pk = [w for w in ref["timer"] if w != "0"]
        ph = ref["timer"].get(pk[0], 0.0) if pk else 0.0
        pm = md["timer"].get(pk[0], 0.0) if pk else 0.0
        lh = ref["pmc"].get("SQ_WAIT_CNT_LGKM", 0.0)
        lm = md["lgkm"]
        wrel = (w0m - w0h) / w0h if w0h else 0.0
        print(
            f"{name:28s} | {w0h:7.2f} {w0m:7.2f} {wrel:+5.1%} | "
            f"{ph:7.2f} {pm:7.2f} | {lh:6.2f} {lm:6.2f}"
        )
        if w0h > 0 and abs(wrel) > 0.02:
            failures.append(
                f"FAIL WMMA {name}: hw={w0h:.2f} md={w0m:.2f} ({wrel:+.1%})"
            )
        if ph > 0 and abs(pm - ph) / ph > 0.05:
            failures.append(
                f"FAIL PEER {name}: hw={ph:.2f} md={pm:.2f} "
                f"({(pm - ph) / ph:+.1%})"
            )

    # Structural invariants proven by Study B1/B2:
    # 1. Same-SIMD async LDS/VMEM peers slip WMMA strictly above baseline (136).
    base_w0 = model_results["b1_wmma_alone"]["timer"]["0"]
    for same_case in (
        "b1_ds_ld128_n4_same_wmma",
        "b1_ds_ld128_n8_k4_same_wmma",
        "b1_ds_st128_n4_same_wmma",
        "b1_gld128_l0v_n4_same_wmma",
    ):
        slip = model_results[same_case]["timer"]["0"] - base_w0
        if slip < 0.20:
            failures.append(
                f"FAIL INVARIANT {same_case}: same-SIMD WMMA slip={slip:+.2f} < 0.20"
            )
    # 2. Sibling-SIMD (0x03) peer produces zero WMMA slip.
    sib_slip = model_results["b1_ds_ld128_n4_sib_wmma"]["timer"]["0"] - base_w0
    if abs(sib_slip) > 0.05:
        failures.append(
            f"FAIL INVARIANT b1_ds_ld128_n4_sib_wmma: sibling slip={sib_slip:+.2f} != 0"
        )
    # 3. Peer wave has strict VGPR-port priority (zero LDS return deferral).
    alone_lgkm = model_results["b1_ds_ld128_n4_alone"]["lgkm"]
    same_lgkm = model_results["b1_ds_ld128_n4_same_wmma"]["lgkm"] / 5.0
    if abs(same_lgkm - alone_lgkm) > 1.0:
        failures.append(
            f"FAIL INVARIANT peer priority: same_wmma lgkm/iter={same_lgkm:.2f} "
            f"vs alone={alone_lgkm:.2f}"
        )

    print(f"\ncases={len(cases)} failures={len(failures)}")
    for msg in failures:
        print(msg)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
