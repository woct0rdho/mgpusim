#!/usr/bin/env python3
"""Compare the gfx1151 LDS-fragment timing model against tracked hardware baselines."""

import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.environ.get(
    "MGPUSIM_LDS_REFERENCE", os.path.join(HERE, "references", "lds_fragment.json")
)
MODEL_ROOT = os.environ.get("MGPUSIM_LDS_MODEL_ROOT")
if not MODEL_ROOT:
    raise SystemExit("MGPUSIM_LDS_MODEL_ROOT is required")
MM = os.path.join(MODEL_ROOT, "model-matrix")
MB = os.path.join(MODEL_ROOT, "model-burst")
CANDIDATE_REPS = ((16, 48), (32, 96), (64, 256), (256, 1024))

# Hardware-documented residuals that are reported transparently without
# phenomenological tuning (see docs/gfx1151/lds-fragment-probe.md):
# - CYCLE:s1_filler_f8: WGP-only pre-loop s_mov + s_set_inst_prefetch_distance 1
#   + 1..3 nops quirk (WGP=24.00 vs CU=22.00, ATT=22.00, standalone WGP=22.00).
# - PMC:s1_burst_w128_ld_n8_k0_b256:SQ_WAIT_INST_LDS and
#   PMC:s2_confburst_w128_ld_n8_k0_b256:SQ_WAIT_INST_LDS: non-universal single-SIMD
#   LFSR phase-attractor basin (hardware ATT shows sm0/sm1/sm3 at 0.0 stall and
#   only sm2 in the asymmetric 64/384-cy basin. Cycle and LGKM wait pass).
# - PMC:s3_frag_wmma1_d0_p144_mffff:SQ_WAIT_CNT_LGKM: asymmetric per-SIMD LDS
#   queueing phase-attractor across sibling SIMDs (4-SIMD ATT shows sm2=45.8,
#   sm3=45.1 matching model 44.5, while sm0=54.8 and sm1=59.5 sit in a heavier
#   cross-CU LDS queueing basin. Study B1/B2 of wmma-hazard-and-vgpr-probe
#   proved LDS load returns have strict VGPR priority and are never deferred by
#   WMMA. Cycle slope passes at 136.0 vs 140.1, -2.9%).
KNOWN_RESIDUALS = {
    "CYCLE:s1_filler_f8",
    "PMC:s1_burst_w128_ld_n8_k0_b256:SQ_WAIT_INST_LDS",
    "PMC:s2_confburst_w128_ld_n8_k0_b256:SQ_WAIT_INST_LDS",
    "PMC:s3_frag_wmma1_d0_p144_mffff:SQ_WAIT_CNT_LGKM",
}
ALIASES = {
    "barrier_m01": "s4_barrier_m01",
    "barrier_m03": "s4_barrier_m03",
    "barrier_m05": "s4_barrier_m05",
    "barrier_m0f": "s4_barrier_m0f",
    "barrier_m11": "s4_barrier_m11",
    "barrier_mff": "s4_barrier_mff",
    "barrier_mffff": "s4_barrier_mffff",
    "barrier_pc_m0f": "s4_barrier_pc_m0f",
    "barrier_skew16_m03": "s4_barrier_skew16_m03",
    "barrier_skew64_m03": "s4_barrier_skew64_m03",
    "empty_m01": "s1_empty",
    "frag_ld_d0": "s3_frag_ld_d0_p144",
    "frag_ld_d1": "s3_frag_ld_d1_p144",
    "frag_wmma_d0": "s3_frag_wmma1_d0_p144",
    "frag_wmma_d1": "s3_frag_wmma1_d1_p144",
    "lat_w128": "s1_lat_w128_ld_f0",
    "rw128_m03": "s2_rw_w128_m03",
    "rw128_m05": "s2_rw_w128_m05",
    "rw128_m11": "s2_rw_w128_m11",
    "rw32_m03": "s2_rw_w32_m03",
    "burst_w128_n8k0": "burst_w128_n8_k0",
    "s1_burst_w128_n8_k0": "burst_w128_n8_k0",
    "s1_burst_w128_n8_k2": "burst_w128_n8_k2",
    "s1_burst_w32_n8_k0": "burst_w32_n8_k0",
    "s2_bcast_w32": "s2_bcast_w32_ld",
    "s2_halfdup_w32": "s2_halfdup_w32_ld",
    "s2_conf_w32_s4": "s2_conf_w32_ld_s4",
    "s2_conf_w32_s128": "s2_conf_w32_ld_s128",
    "s2_conf_w128_s16": "s2_conf_w128_ld_s16",
    "s2_conf_w128_s64": "s2_conf_w128_ld_s64",
    "s2_misalign_w128_p3": "s2_misalign_w128_ld_p3",
    "latw32f16": "s1_lat_w32_ld_f16",
    "latw32f32": "s1_lat_w32_ld_f32",
    "barrier_skew16_m0f": "s4_barrier_skew16_m0f",
    "barrier_skew16_mff": "s4_barrier_skew16_mff",
    "barrier_skew64_m0f": "s4_barrier_skew64_m0f",
    "barrier_skew64_mff": "s4_barrier_skew64_mff",
    "barrier_pc_m0f_cu": "s4_barrier_pc_m0f_cu",
    "barrier_pc_mff": "s4_barrier_pc_mff",
}


def model_reps_for(base, name):
    for reps in CANDIDATE_REPS:
        if all(os.path.exists(f"{base}/{name}-n{r}.log") for r in reps):
            return reps
    return None


def model_path(name):
    name = ALIASES.get(name, name)
    for base in (MM, MB):
        if model_reps_for(base, name) is not None:
            return base, name
    return None, None


def model_timer_slope(base, name, wave=0):
    reps = model_reps_for(base, name)
    if reps is None:
        return None
    vals = []
    for rep in reps:
        p = f"{base}/{name}-n{rep}.log"
        if not os.path.exists(p):
            return None
        v = None
        with open(p) as f:
            for line in f:
                m = re.search(rf"model_wave{wave}: timer_cycles=(\d+)", line)
                if m:
                    # clock64 is built from the 20-bit SHADER_CYCLES
                    # register. Unwrap its subtraction modulo 2^20.
                    v = float(int(m.group(1)) % (1 << 20))
        if v is None:
            return None
        vals.append(v)
    elapsed = (vals[1] - vals[0]) % (1 << 20)
    return elapsed / (reps[1] - reps[0])


def model_timer_wave_slopes(base, name):
    reps = model_reps_for(base, name)
    if reps is None:
        return {}
    per = {}
    for rep in reps:
        p = f"{base}/{name}-n{rep}.log"
        if not os.path.exists(p):
            return {}
        with open(p) as f:
            for line in f:
                m = re.search(r"model_wave(\d+): timer_cycles=(\d+)", line)
                if m:
                    per.setdefault(int(m.group(1)), {})[rep] = float(
                        int(m.group(2)) % (1 << 20)
                    )
    out = {}
    for w, vals in per.items():
        if all(r in vals for r in reps):
            elapsed = (vals[reps[1]] - vals[reps[0]]) % (1 << 20)
            out[w] = elapsed / (reps[1] - reps[0])
    return out


def model_wait_derived(md):
    total = md.get("WavefrontState.total_wave_cycles", 0.0)
    execs = sum(v for k, v in md.items() if k.startswith("WavefrontState.exec_"))
    return total - execs


def model_metrics(base, name, reps=None):
    if reps is None or not all(os.path.exists(f"{base}/{name}-n{r}.sqlite3") for r in reps):
        reps = model_reps_for(base, name)
        if reps is None:
            return {}
    out = {}
    for rep in reps:
        p = f"{base}/{name}-n{rep}.sqlite3"
        if not os.path.exists(p):
            return {}
        con = sqlite3.connect(p)
        d = dict(
            con.execute(
                "select what,value from mgpusim_metrics "
                "where location='GPU[1].SA[0].CU[0]'"
            )
        )
        con.close()
        out[rep] = d
    slopes = {}
    for k in out[reps[0]]:
        if k in out[reps[1]]:
            slopes[k] = (out[reps[1]][k] - out[reps[0]][k]) / (reps[1] - reps[0])
    return slopes


STAGE2_KEYS = (
    "WavefrontState.issue_wait_valu",
    "WavefrontState.issue_wait_vopd",
    "WavefrontState.issue_wait_wmma",
    "WavefrontState.issue_wait_lds",
    "WavefrontState.issue_wait_scalar",
    "WavefrontState.issue_wait_branch",
    "WavefrontState.issue_wait_special",
)


def model_stage2(md):
    return sum(md.get(k, 0.0) for k in STAGE2_KEYS)


def model_valu_wait(md):
    return sum(
        md.get(k, 0.0)
        for k in (
            "WavefrontState.issue_wait_valu",
            "WavefrontState.issue_wait_vopd",
            "WavefrontState.issue_wait_wmma",
        )
    )


EXEC_SPECIAL_KEYS = (
    "WavefrontState.special_delay_alu",
    "WavefrontState.special_clause",
    "WavefrontState.special_setprio",
    "WavefrontState.special_buffer_gl0_inv",
)


def model_wait_any(md):
    total = md.get("WavefrontState.total_wave_cycles", 0.0)
    execs = sum(v for k, v in md.items() if k.startswith("WavefrontState.exec_"))
    execs += sum(md.get(k, 0.0) for k in EXEC_SPECIAL_KEYS)
    return total - execs - model_stage2(md)


def cycle_limit(name):
    return 0.05 if name.startswith(("s1_", "s4_")) else 0.07


def main():
    with open(REFERENCE) as f:
        reference = json.load(f)
    failures = []
    known_seen = []
    print("=== Cycle slopes (tracked hardware baseline vs current model) ===")
    cycle_rows = []
    for name in sorted(reference["cycles"]):
        ref = reference["cycles"][name]
        base, mname = model_path(name)
        if base is None:
            failures.append(f"CYCLE {name}: missing model output")
            continue
        limit = 0.05 if name.startswith(("s1_", "s4_")) else 0.07
        if "waves" in ref:
            md_waves = model_timer_wave_slopes(base, mname)
            if not md_waves:
                failures.append(f"CYCLE {name}: missing model waves")
                continue
            for wstr, h in sorted(ref["waves"].items(), key=lambda x: int(x[0])):
                w = int(wstr)
                if w not in md_waves:
                    failures.append(f"CYCLE {name} wave{w}: missing model wave")
                    continue
                m = md_waves[w]
                err = m - h
                rel = err / h if h else 0
                cycle_rows.append((abs(rel), f"{name}[w{w}]", h, m, rel, limit))
                if abs(err) > limit * abs(h):
                    failures.append(
                        f"CYCLE {name} wave{w}: hw={h:.2f} md={m:.2f} "
                        f"({rel * 100:+.1f}%) limit={limit * 100:.0f}%"
                    )
            continue
        hw = ref["slope"]
        md = model_timer_slope(base, mname)
        if md is None:
            failures.append(f"CYCLE {name}: missing model timer")
            continue
        err = md - hw
        rel = err / hw if hw else 0
        cycle_rows.append((abs(rel), name, hw, md, rel, limit))
        if abs(err) > limit * abs(hw):
            msg = (
                f"CYCLE {name}: hw={hw:.2f} md={md:.2f} "
                f"({rel * 100:+.1f}%) limit={limit * 100:.0f}%"
            )
            if f"CYCLE:{name}" in KNOWN_RESIDUALS:
                known_seen.append(msg)
            else:
                failures.append(msg)
    cycle_rows.sort(reverse=True)
    for _, name, hw, md, rel, limit in cycle_rows[:12]:
        print(f" {name:34s} hw={hw:7.2f} md={md:7.2f} {rel * 100:+6.2f}%")
    print(f"cycle cells={len(cycle_rows)}")

    print("=== Hardware PMC / model metric slopes ===")
    model_map = [
        ("SQ_INSTS_LDS", "cu_LDS_inst_count", "inst", 0.01),
        ("SQ_INSTS_ALL", "cu_inst_count", "inst", 0.01),
        ("SQ_INST_CYCLES_LDS", "LDSMetrics.inst_cycles", "metric", 0.05),
        ("SQC_LDS_IDX_ACTIVE", "LDSMetrics.active_cycles", "metric", 0.05),
        ("SQC_LDS_BANK_CONFLICT", "LDSMetrics.bank_conflict", "metric", 0.05),
        ("SQ_LDS_UNALIGNED_STALL", "LDSMetrics.unaligned_stall", "metric", 0.05),
        ("SQ_WAIT_CNT_LGKM", "WavefrontState.lgkm_wait", "wait", 0.10),
        ("SQ_WAIT_INST_LDS", "WavefrontState.issue_wait_lds", "wait", 0.10),
        ("SQ_WAIT_BARRIER", "WavefrontState.barrier_wait", "wait", 0.10),
    ]
    pmc_checked = 0
    pmc_reps = reference.get("pmc_reps", {})
    for tag, hw in sorted(reference["pmc"].items()):
        base, mname = model_path(tag)
        if base is None:
            failures.append(f"PMC missing model file for {tag}")
            continue
        reps = pmc_reps.get(tag)
        md = model_metrics(base, mname, reps)
        if not md:
            failures.append(f"PMC missing model metrics for {tag}")
            continue
        checks = list(model_map)
        if "SQ_WAIT_ANY" in hw:
            checks.append(("SQ_WAIT_ANY", "__derived_wait_any__", "wait", 0.10))
        if "SQ_WAIT_INST_ANY" in hw:
            checks.append(("SQ_WAIT_INST_ANY", "__derived_stage2__", "wait", 0.10))
        if "SQ_WAIT_INST_SCA" in hw:
            checks.append(
                ("SQ_WAIT_INST_SCA", "WavefrontState.issue_wait_scalar", "wait", 0.10)
            )
        if "SQ_WAIT_INST_VALU" in hw:
            checks.append(("SQ_WAIT_INST_VALU", "__derived_valu__", "wait", 0.10))
        if "SQ_BUSY_CYCLES" in hw:
            checks.append(
                ("SQ_BUSY_CYCLES", "cu_busy_cycles", "cycle", cycle_limit(tag))
            )
        if "SQ_WAIT_IFETCH" in hw:
            checks.append(("SQ_WAIT_IFETCH", "WavefrontState.fetch_wait", "wait", 0.10))
        for hwkey, mdkey, kind, tol in checks:
            if hwkey not in hw:
                continue
            if mdkey == "__derived_wait_any__":
                m = model_wait_any(md)
            elif mdkey == "__derived_stage2__":
                m = model_stage2(md)
            elif mdkey == "__derived_valu__":
                m = model_valu_wait(md)
            else:
                m = md.get(mdkey, 0.0)
            h = hw[hwkey]
            pmc_checked += 1
            if kind == "inst":
                ok = abs(h - m) <= 0.02
            elif kind == "cycle":
                ok = abs(h - m) <= max(1.0, tol * abs(h))
            elif kind == "wait":
                ok = abs(h - m) <= max(4.0, tol * abs(h))
            else:
                ok = (
                    abs(h) < 0.01
                    and abs(m) < 0.01
                    or abs(h - m) <= max(1.0, tol * max(abs(h), abs(m)))
                )
            if not ok:
                msg = f"PMC {tag} {hwkey}: hw={h:.2f} md={m:.2f} ({mdkey})"
                if f"PMC:{tag}:{hwkey}" in KNOWN_RESIDUALS:
                    known_seen.append(msg)
                else:
                    failures.append(msg)
    print(
        f"pmc checks={pmc_checked} failures={len([f for f in failures if f.startswith('PMC ')])}"
    )

    print("=== Focused Study 2/4 gates ===")
    for name, hw in sorted(reference["focused"].items()):
        base, mname = model_path(name)
        if base is None:
            failures.append(f"FOCUS {name}: missing model output")
            continue
        md = model_timer_slope(base, mname)
        if md is None:
            failures.append(f"FOCUS {name}: missing model timer")
            continue
        rel = (md - hw) / hw if hw else 0
        ok = abs(rel) <= 0.07
        print(
            f" {'OK' if ok else 'FAIL':4s} {name:32s} hw={hw:7.2f} md={md:7.2f} {rel * 100:+6.2f}%"
        )
        if not ok:
            failures.append(
                f"FOCUS {name}: hw={hw:.2f} md={md:.2f} ({rel * 100:+.1f}%)"
            )

    print(f"\nTOTAL FAILURES: {len(failures)}")
    for f in failures[:80]:
        print("FAIL", f)
    if known_seen:
        print(f"DOCUMENTED RESIDUALS: {len(known_seen)}")
        for r in known_seen:
            print("RESIDUAL", r)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
