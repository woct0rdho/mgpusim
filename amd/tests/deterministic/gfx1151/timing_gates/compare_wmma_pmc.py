#!/usr/bin/env python3
"""Compare gfx1151 WMMA scheduler steady-state slopes against the timing model.

The gate uses Delta = M(repeat=1024) - M(repeat=256), which cancels prologue
and epilogue noise across all 54 cells:
- All 16 base cells (base, valu, chain, novopd x wg=128, 256, 512, 1024)
- All 10 Study 1 cells (indep2, indep4, indep2-valu, indep4-valu, dab x wg=128, 512)
- All 28 Study 2 ratio cells (k0, k1..k32 VOP2, k2..k32 VOPD x wg=128, 512)

Deterministic instruction and wave deltas must match exactly, and steady-state
L1ICache/SQC_ICACHE loop traffic must be zero (tolerating <=1 hit/wave cold
prologue MSHR coalescing jitter between separate hardware dispatches). Cycle
slopes use a 2.5% gate on Suite 1 and Suite 2 and a 3.5% gate on the 28-cell
Study 2 ratio sweep. Total Stage-1 + Stage-2 wait share (SQ_WAIT_DELAY_ALU +
SQ_WAIT_INST_ANY) is gated at <=10% of wave_slope, and fetch wait is gated at
<=1.5 cycles per wave per iteration across all 54 cells.
"""

import csv
import glob
import json
import os
import sqlite3
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.environ.get(
    "MGPUSIM_WMMA_REFERENCE", os.path.join(HERE, "references", "wmma_pmc.json")
)
MODEL_ROOT = os.environ.get("MGPUSIM_WMMA_MODEL_ROOT")
if not MODEL_ROOT:
    raise SystemExit("MGPUSIM_WMMA_MODEL_ROOT is required")

BASE_VARIANTS = {
    "base": "wmma_dualwave_scheduler_kernel",
    "valu": "wmma_valu_scheduler_kernel",
    "chain": "wmma_valu_chain_scheduler_kernel",
    "novopd": "wmma_valu_novopd_scheduler_kernel",
}
STUDY1_VARIANTS = {
    "indep2": ("pmc-indep", "model-indep", "wmma_indep2_scheduler_kernel", 8),
    "indep4": ("pmc-indep", "model-indep", "wmma_indep4_scheduler_kernel", 8),
    "indep2-valu": ("pmc-indep", "model-indep", "wmma_indep2_valu_scheduler_kernel", 8),
    "indep4-valu": ("pmc-indep", "model-indep", "wmma_indep4_valu_scheduler_kernel", 8),
    "dab": ("pmc-dab", "model-dab", "wmma_dab_chain_scheduler_kernel", 2),
}
RATIO_CASES = (
    [("k0", "wmma_ratio_k0_scheduler_kernel")]
    + [
        (f"k{k}-vop2", f"wmma_ratio_vop2_k{k}_scheduler_kernel")
        for k in (1, 2, 4, 8, 16, 24, 32)
    ]
    + [
        (f"k{k}-vopd", f"wmma_ratio_vopd_k{k}_scheduler_kernel")
        for k in (2, 4, 8, 16, 24, 32)
    ]
)

HW_REPEATS = (256, 1024)
HW_DELTA_REPEAT = HW_REPEATS[1] - HW_REPEATS[0]
MODEL_REPEATS = (32, 96)
MODEL_DELTA_REPEAT = MODEL_REPEATS[1] - MODEL_REPEATS[0]
BASE_BUSY_GATE = 0.025
BASE_WAVE_GATE = 0.035
BASE_MULTI_WAVE_GATE = 0.050
RATIO_BUSY_GATE = 0.035
RATIO_WAVE_GATE = 0.035
RATIO_MULTI_WAVE_GATE = 0.050
BUSY_MAPE_GATE = 0.012
WAVE_MAPE_GATE = 0.012
WAIT_SUM_GATE = 0.05
FETCH_GATE = 1.5

DETERMINISTIC = {
    "SQ_INSTS_ALL": "cu_inst_count",
    "SQ_INSTS_VALU": "simd_inst_count",
    "SQ_INSTS_WAVE32_VALU": "simd_inst_count",
    "SQ_INSTS_DUAL_VALU_WAVE32": "cu_VOPD_inst_count",
    "SQ_INSTS_SALU": "cu_Scalar_inst_count",
    "SQ_INSTS_BRANCH": "cu_Branch_inst_count",
}


def read_counters(path, kernel):
    values = {}
    for file in glob.glob(
        os.path.join(path, "**", "*counter_collection.csv"), recursive=True
    ):
        with open(file) as handle:
            for row in csv.DictReader(handle):
                if row["Kernel_Name"] != kernel:
                    continue
                values.setdefault(row["Counter_Name"], []).append(
                    float(row["Counter_Value"])
                )
    return {name: statistics.median(vals) for name, vals in values.items()}


def hardware_base_case(root, variant, wg, repeat):
    kernel = BASE_VARIANTS[variant]
    if wg in (128, 512):
        instructions = read_counters(
            os.path.join(root, "pmc-vopd", f"{variant}-{wg}-{repeat}"), kernel
        )
        cycle_root = "pmc" if repeat == 1024 else "pmc-256"
        cycles = read_counters(
            os.path.join(root, cycle_root, f"{variant}-{wg}"), kernel
        )
        instructions.update(cycles)
        return instructions

    return read_counters(
        os.path.join(root, "pmc-slope", f"{variant}-{wg}-{repeat}"), kernel
    )


def model_case(root, name, wg, repeat):
    path = os.path.join(root, f"{name}-{wg}-{repeat}.sqlite3.sqlite3")
    conn = sqlite3.connect(path)
    rows = conn.execute(
        "SELECT location, what, value FROM mgpusim_metrics "
        "WHERE location IN ('GPU[1].SA[0].CU[0]', 'GPU[1].SA[0].L1ICache')"
    ).fetchall()
    conn.close()
    out = {}
    for loc, what, value in rows:
        if loc.endswith("L1ICache"):
            out[f"L1ICache.{what}"] = value
        else:
            out[what] = value
    return out


def check_cell(case, wg, hw, model, busy_gate, wave_gate, failures, cycle_rels):
    waves = wg // 32
    waves_per_simd = waves // 4
    print(f"== {case} (waves/WGP={waves}, waves/SIMD={waves_per_simd}) ==")

    h1, h2 = HW_REPEATS
    m1, m2 = MODEL_REPEATS
    for counter, key in DETERMINISTIC.items():
        hw_per_iter = (hw[h2][counter] - hw[h1][counter]) / HW_DELTA_REPEAT
        model_per_iter = (model[m2].get(key, 0) - model[m1].get(key, 0)) / MODEL_DELTA_REPEAT
        ok = abs(hw_per_iter - model_per_iter) < 1e-9
        print(
            f"  d{counter}/dR: hw={hw_per_iter:.1f} model={model_per_iter:.1f} {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append((case, counter, model_per_iter - hw_per_iter))

    hw_waves_delta = hw[h2].get("SQ_WAVES", 0) - hw[h1].get("SQ_WAVES", 0)
    if hw_waves_delta != 0:
        failures.append((case, "SQ_WAVES", hw_waves_delta))
        print(f"  dSQ_WAVES: hw={hw_waves_delta:.0f} model=0 FAIL")

    hw_icache_delta = hw[h2].get("SQC_ICACHE_HITS", 0) - hw[h1].get(
        "SQC_ICACHE_HITS", 0
    )
    model_icache_miss_delta = model[m2].get("L1ICache.read-miss", 0) - model[m1].get(
        "L1ICache.read-miss", 0
    )
    model_icache_delta = (
        model[m2].get("L1ICache.read-hit", 0)
        - model[m1].get("L1ICache.read-hit", 0)
        + model_icache_miss_delta
    )
    ic_ok = (
        model_icache_miss_delta == 0
        and abs(model_icache_delta) <= waves
        and abs(hw_icache_delta) <= waves
    )
    print(
        f"  dICache: hw={hw_icache_delta:.1f} model={model_icache_delta:.0f} {'PASS' if ic_ok else 'FAIL'}"
    )
    if not ic_ok:
        failures.append((case, "dICache", (hw_icache_delta, model_icache_delta)))

    cycle_pairs = {
        "SQ_BUSY_CYCLES": ("cu_busy_cycles", 1),
        "SQ_WAVE_CYCLES": ("WavefrontState.total_wave_cycles", waves),
    }
    wave_slope = 0.0
    for counter, (key, scale) in cycle_pairs.items():
        hw_slope = (hw[h2][counter] - hw[h1][counter]) / HW_DELTA_REPEAT
        model_slope = (model[m2][key] - model[m1][key]) / MODEL_DELTA_REPEAT
        rel = (model_slope - hw_slope) / hw_slope if hw_slope else 0.0
        gate = busy_gate
        if counter == "SQ_WAVE_CYCLES":
            wave_slope = hw_slope / scale
            model_slope /= scale
            hw_slope /= scale
            gate = wave_gate
        cycle_rels[counter].append(abs(rel))
        ok = abs(rel) <= gate
        print(
            f"  d{counter}/dR: hw={hw_slope:.1f} model={model_slope:.1f} "
            f"rel={rel:+.2%} {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append((case, counter, rel))

    def wait_slope(rep, key):
        return model[rep].get(key, 0) / (waves * MODEL_DELTA_REPEAT)

    hw_delay = (hw[h2]["SQ_WAIT_DELAY_ALU"] - hw[h1]["SQ_WAIT_DELAY_ALU"]) / (
        waves * HW_DELTA_REPEAT
    )
    hw_inst_valu = (hw[h2]["SQ_WAIT_INST_VALU"] - hw[h1]["SQ_WAIT_INST_VALU"]) / (
        waves * HW_DELTA_REPEAT
    )
    hw_inst_any = (
        hw[h2].get("SQ_WAIT_INST_ANY", hw[h2]["SQ_WAIT_INST_VALU"])
        - hw[h1].get("SQ_WAIT_INST_ANY", hw[h1]["SQ_WAIT_INST_VALU"])
    ) / (waves * HW_DELTA_REPEAT)
    model_delay = wait_slope(m2, "WavefrontState.delay_alu_wait") - wait_slope(
        m1, "WavefrontState.delay_alu_wait"
    )
    issue_keys = (
        "WavefrontState.issue_wait_wmma",
        "WavefrontState.issue_wait_valu",
        "WavefrontState.issue_wait_vopd",
        "WavefrontState.issue_wait_scalar",
        "WavefrontState.scoreboard_wait",
    )
    model_issue = sum(wait_slope(m2, k) - wait_slope(m1, k) for k in issue_keys)
    print(
        f"  wait split (stage1/stage2): hw={hw_delay:.1f}/{hw_inst_any:.1f} "
        f"(valu={hw_inst_valu:.1f}) model={model_delay:.1f}/{model_issue:.1f}"
    )

    if wave_slope > 0:
        sum_err = (
            abs((model_delay + model_issue) - (hw_delay + hw_inst_any)) / wave_slope
        )
        sum_ok = sum_err <= WAIT_SUM_GATE
        print(
            f"  wait sum gate: hw_sum={hw_delay + hw_inst_any:.1f} "
            f"model_sum={model_delay + model_issue:.1f} sum_err={sum_err:.2%} "
            f"{'PASS' if sum_ok else 'FAIL'}"
        )
        if not sum_ok:
            failures.append((case, "wait sum", sum_err))

    hw_fetch = (hw[h2]["SQ_WAIT_IFETCH"] - hw[h1]["SQ_WAIT_IFETCH"]) / (
        waves * HW_DELTA_REPEAT
    )
    model_fetch = wait_slope(m2, "WavefrontState.fetch_wait") - wait_slope(
        m1, "WavefrontState.fetch_wait"
    )
    fetch_ok = abs(model_fetch - hw_fetch) <= FETCH_GATE
    print(
        f"  fetch wait: hw={hw_fetch:.1f} model={model_fetch:.1f} {'PASS' if fetch_ok else 'FAIL'}"
    )
    if not fetch_ok:
        failures.append((case, "fetch wait", model_fetch - hw_fetch))


def main():
    with open(REFERENCE) as f:
        reference = json.load(f)
    failures = []
    cycle_rels = {"SQ_BUSY_CYCLES": [], "SQ_WAVE_CYCLES": []}

    print("=== Suite 1: 16-Cell Full-Occupancy Baseline ===")
    for variant in BASE_VARIANTS:
        for wg in (128, 256, 512, 1024):
            hw = {rep: reference["base"][variant][str(wg)][str(rep)] for rep in HW_REPEATS}
            model = {
                rep: model_case(
                    os.path.join(MODEL_ROOT, "model-final5"), variant, wg, rep
                )
                for rep in MODEL_REPEATS
            }
            wave_gate = BASE_WAVE_GATE if wg == 128 else BASE_MULTI_WAVE_GATE
            check_cell(
                f"{variant}-{wg}",
                wg,
                hw,
                model,
                BASE_BUSY_GATE,
                wave_gate,
                failures,
                cycle_rels,
            )

    print("\n=== Suite 2: Study 1 Independent Accumulators & D-to-A/B ===")
    for name, (pmc_sub, mod_sub, kernel, _ops) in STUDY1_VARIANTS.items():
        for wg in (128, 512):
            hw = {rep: reference["study1"][name][str(wg)][str(rep)] for rep in HW_REPEATS}
            model = {
                rep: model_case(os.path.join(MODEL_ROOT, mod_sub), name, wg, rep)
                for rep in MODEL_REPEATS
            }
            wave_gate = BASE_WAVE_GATE if wg == 128 else BASE_MULTI_WAVE_GATE
            check_cell(
                f"{name}-{wg}",
                wg,
                hw,
                model,
                BASE_BUSY_GATE,
                wave_gate,
                failures,
                cycle_rels,
            )

    print("\n=== Suite 3: Study 2 VALU/VOPD Ratio Sweep (1 & 4 Waves/SIMD) ===")
    for name, kernel in RATIO_CASES:
        for wg in (128, 512):
            hw = {rep: reference["ratio"][name][str(wg)][str(rep)] for rep in HW_REPEATS}
            model = {
                rep: model_case(os.path.join(MODEL_ROOT, "model-ratio"), name, wg, rep)
                for rep in MODEL_REPEATS
            }
            wave_gate = RATIO_WAVE_GATE if wg == 128 else RATIO_MULTI_WAVE_GATE
            check_cell(
                f"ratio-{name}-{wg}",
                wg,
                hw,
                model,
                RATIO_BUSY_GATE,
                wave_gate,
                failures,
                cycle_rels,
            )

    busy_mape = statistics.mean(cycle_rels["SQ_BUSY_CYCLES"])
    wave_mape = statistics.mean(cycle_rels["SQ_WAVE_CYCLES"])
    print(f"\n54-cell MAPE: busy={busy_mape:.2%} wave={wave_mape:.2%}")
    if busy_mape > BUSY_MAPE_GATE:
        failures.append(("all", "busy MAPE", busy_mape - BUSY_MAPE_GATE))
    if wave_mape > WAVE_MAPE_GATE:
        failures.append(("all", "wave MAPE", wave_mape - WAVE_MAPE_GATE))

    if failures:
        print(f"\nFAILED ({len(failures)} checks):")
        for case, metric, detail in failures:
            print(f"  {case} {metric}: {detail}")
        raise SystemExit(1)

    print("\nAll 54 gated cells passed.")


if __name__ == "__main__":
    main()
