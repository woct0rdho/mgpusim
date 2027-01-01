#!/usr/bin/env python3
"""Compare load-use baseline and Studies 1-4 against the timing model."""

import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.environ.get(
    "MGPUSIM_LOAD_USE_REFERENCE", os.path.join(HERE, "references", "load_use.json")
)
MODEL_ROOT = os.environ.get("MGPUSIM_LOAD_USE_MODEL_ROOT")
if not MODEL_ROOT:
    raise SystemExit("MGPUSIM_LOAD_USE_MODEL_ROOT is required")
MODEL = os.path.join(MODEL_ROOT, "load-use-model-slope")
S1_MODEL = os.path.join(MODEL_ROOT, "s1-final-model")
S2_MODEL = os.path.join(MODEL_ROOT, "s2-fixed-model")
S3_MODEL = os.path.join(MODEL_ROOT, "s3-final-model")
S4_MODEL = os.path.join(MODEL_ROOT, "s4-fixed-model")
HW_REPEATS = (256, 1024)
MODEL_REPEATS = (32, 96)
MODEL_RING64_REPEATS = (64, 128)
MODEL_S3_HEAVY_REPEATS = (16, 48)
LOADS = (1, 2, 4)
GATED_MASKS = ("0x01", "0x03", "0x0f", "0xff")
DIAGNOSTIC_MASKS = ()
GATE = 0.025
WAIT_GATE = 0.05
STUDY_GATE = 0.05
STUDY3_GATE = 0.05
STUDY4_GATE = 0.05
STUDY4_WAIT_GATE = 0.05

WAVE_CYCLES_RE = re.compile(r"wave(\d+): cycles=(\d+) ")


def model_metrics(root, name):
    db = sqlite3.connect(f"{root}/{name}.sqlite3.sqlite3")
    values = dict(
        db.execute(
            "select what,value from mgpusim_metrics where location='GPU[1].SA[0].CU[0]'"
        )
    )
    db.close()
    return values


def model_sgetreg_cycles(root, name):
    """Return total in-kernel HW_REG_SHADER_CYCLES across active waves.

    The tracked hardware baseline in references/load_use.json records the
    in-kernel s_getreg_b32 timer (active_load_wave_avg_cycles), which excludes
    the untimed outer-loop header/tail outside the timer brackets. Comparing
    the simulator's matching s_getreg_b32 wave output keeps hardware and model
    on the exact same counter definition.
    """
    wave_cycles = {}
    with open(f"{root}/{name}.log") as f:
        for line in f:
            m = WAVE_CYCLES_RE.search(line)
            if m:
                wave_cycles[int(m.group(1))] = int(m.group(2))
    if not wave_cycles:
        raise RuntimeError(f"missing wave cycles in {root}/{name}.log")
    return float(sum(wave_cycles.values()))


def model_slopes(root, t1, t2, n1=MODEL_REPEATS[0], n2=MODEL_REPEATS[1], waves=1, loads=1, n_prefix=""):
    a = model_metrics(root, f"{t1}-{n_prefix}{n1}")
    b = model_metrics(root, f"{t2}-{n_prefix}{n2}")
    c1 = model_sgetreg_cycles(root, f"{t1}-{n_prefix}{n1}")
    c2 = model_sgetreg_cycles(root, f"{t2}-{n_prefix}{n2}")
    total = (c2 - c1) / (n2 - n1) / (waves * loads)
    wait = (
        (b["WavefrontState.vmem_wait"] - a["WavefrontState.vmem_wait"])
        / (n2 - n1)
        / (waves * loads)
    )
    return total, wait


def main():
    with open(REFERENCE) as f:
        ref = json.load(f)
    failures = []

    for mask in GATED_MASKS + DIAGNOSTIC_MASKS:
        waves = int(mask, 16).bit_count()
        gated = mask in GATED_MASKS
        print(
            f"== load-mask={mask} ({waves} active waves) "
            f"{'GATED' if gated else 'DIAGNOSTIC'}"
        )
        for loads in LOADS:
            hw = [ref["baseline"][mask][str(loads)]["cycles"][str(r)] for r in HW_REPEATS]
            c = [model_sgetreg_cycles(MODEL, f"{mask}-{loads}-{r}") for r in MODEL_REPEATS]
            hw_slope = (hw[1] - hw[0]) / ((HW_REPEATS[1] - HW_REPEATS[0]) * loads)
            md_dn = MODEL_REPEATS[1] - MODEL_REPEATS[0]
            model_slope = (c[1] / waves - c[0] / waves) / (md_dn * loads)
            rel = model_slope / hw_slope - 1
            ok = abs(rel) <= GATE
            print(
                f"  loads={loads}: hw={hw_slope:.2f} model={model_slope:.2f} "
                f"{rel:+.2%} {'PASS' if ok else 'FAIL'}"
            )
            if gated and not ok:
                failures.append((mask, loads, rel))
            if mask == "0x01":
                m_pair = [model_metrics(MODEL, f"{mask}-{loads}-{r}") for r in MODEL_REPEATS]
                cu_busy = (m_pair[1]["cu_busy_cycles"] - m_pair[0]["cu_busy_cycles"]) / (md_dn * loads)
                if abs(cu_busy / model_slope - 1.0) > 0.10:
                    failures.append((mask, f"cu_busy-{loads}", cu_busy / model_slope - 1.0))

        for loads in (1, 4):
            hw = [ref["baseline"][mask][str(loads)]["vmcnt"][str(r)] for r in HW_REPEATS]
            model = [model_metrics(MODEL, f"{mask}-{loads}-{r}") for r in MODEL_REPEATS]
            hw_wait = sum(hw) / len(hw)
            md_dn = MODEL_REPEATS[1] - MODEL_REPEATS[0]
            model_wait = (
                model[1]["WavefrontState.vmem_wait"]
                - model[0]["WavefrontState.vmem_wait"]
            ) / (waves * md_dn * loads)
            rel = model_wait / hw_wait - 1
            print(
                f"  vmcnt loads={loads}: hw={hw_wait:.2f} "
                f"model={model_wait:.2f} {rel:+.2%} (diagnostic)"
            )
            if gated and abs(rel) > WAIT_GATE:
                failures.append((mask, f"vmcnt-{loads}", rel))

    print("\n== Study 1: L0V retention and wait")
    for mask in ("0x01", "0x05", "0x03"):
        waves = int(mask, 16).bit_count()
        for ring in (16, 64):
            reps = MODEL_RING64_REPEATS if ring == 64 else MODEL_REPEATS
            mwait = model_slopes(
                S1_MODEL,
                f"{mask}-{ring}",
                f"{mask}-{ring}",
                n1=reps[0],
                n2=reps[1],
                waves=waves,
            )[1]
            hw_wait = ref["study1"][mask][str(ring)]["hw_wait"]
            miss = []
            for n in reps:
                d = dict(
                    sqlite3.connect(
                        f"{S1_MODEL}/{mask}-{ring}-{n}.sqlite3.sqlite3"
                    ).execute(
                        "select what,value from mgpusim_metrics "
                        "where location='GPU[1].SA[0].L1VCache[0]' "
                        "and what in ('read-hit','read-miss')"
                    )
                )
                miss.append(d["read-miss"])
            if mask in ("0x01", "0x05"):
                ok = abs(mwait / hw_wait - 1) <= 0.05 and miss[1] == miss[0]
                print(
                    f"  {mask} ring={ring}: hw_wait={hw_wait:.2f} "
                    f"model_wait={mwait:.2f} miss_delta={miss[1] - miss[0]:.0f} "
                    f"{'PASS' if ok else 'FAIL'}"
                )
                if not ok:
                    failures.append(("Study1", mask, ring))
            else:
                spill = "fit" if miss[1] == miss[0] else "spill"
                print(
                    f"  {mask} ring={ring}: hw_wait={hw_wait:.2f} "
                    f"model_wait={mwait:.2f} miss_delta={miss[1] - miss[0]:.0f} ({spill})"
                )
                if ring == 64 and miss[1] == miss[0]:
                    failures.append(("Study1-spill", mask, ring))

    print("\n== Study 2: dependent/independent hiding")
    for mode in ("dependent", "independent"):
        for ring in (0, 64):
            reps = MODEL_RING64_REPEATS if ring == 64 else MODEL_REPEATS
            tot_errs, wait_errs = [], []
            for pre in (0, 4, 8, 12, 16, 24, 32, 48, 64):
                entry = ref["study2"][mode][str(ring)][str(pre)]
                hw_total, hw_wait = entry["total"], entry["wait"]
                model_total, model_wait = model_slopes(
                    S2_MODEL,
                    f"{mode}-r{ring}-p{pre}",
                    f"{mode}-r{ring}-p{pre}",
                    n1=reps[0],
                    n2=reps[1],
                    n_prefix="n",
                )
                if pre == 0:
                    wait_ok = abs(model_wait - hw_wait) <= 8
                else:
                    wait_ok = abs(model_wait - hw_wait) <= 16
                tot_errs.append(abs(model_total / hw_total - 1))
                if not wait_ok:
                    wait_errs.append((pre, hw_wait, model_wait))
                print(
                    f"  {mode} ring={ring} pre={pre:2}: "
                    f"tot hw={hw_total:.2f} model={model_total:.2f} "
                    f"{model_total / hw_total - 1:+.2%} "
                    f"wait hw={hw_wait:.2f} model={model_wait:.2f} "
                    f"{'PASS' if wait_ok else 'FAIL'}"
                )
                if abs(model_total / hw_total - 1) > STUDY_GATE:
                    failures.append(("Study2-total", mode, ring, pre))
                if wait_errs and wait_errs[-1][0] == pre:
                    failures.append(("Study2-wait", mode, ring, pre))
            if ring == 64:
                print(
                    f"  {mode} ring=64 total max error={max(tot_errs):.2%}"
                )

    print("\n== Study 3: burst scaling")
    for mask in ("0x01", "0x03", "0x05", "0xff"):
        waves = int(mask, 16).bit_count()
        for b in (1, 2, 4, 8, 16):
            hw_total = ref["study3"][mask][str(b)]
            if mask == "0xff" and b >= 8:
                model_total, _ = model_slopes(
                    S3_MODEL,
                    f"{mask}-b{b}",
                    f"{mask}-b{b}",
                    n1=MODEL_S3_HEAVY_REPEATS[0],
                    n2=MODEL_S3_HEAVY_REPEATS[1],
                    waves=waves,
                    loads=b,
                    n_prefix="n",
                )
            else:
                model_total, _ = model_slopes(
                    S3_MODEL,
                    f"{mask}-b{b}",
                    f"{mask}-b{b}",
                    waves=waves,
                    loads=b,
                    n_prefix="n",
                )
            rel = model_total / hw_total - 1
            ok = abs(rel) <= STUDY3_GATE
            print(
                f"  {mask} N={b}: hw={hw_total:.2f} model={model_total:.2f} "
                f"{rel:+.2%} {'PASS' if ok else 'FAIL'}"
            )
            if not ok:
                failures.append(("Study3", mask, b))
    for mask in ("0x01", "0x03", "0x05", "0xff"):
        waves = int(mask, 16).bit_count()
        hw_total = ref["study3_c1"][mask]
        if mask == "0xff":
            model_total, _ = model_slopes(
                S3_MODEL,
                "0xff-c1",
                "0xff-c1",
                n1=MODEL_S3_HEAVY_REPEATS[0],
                n2=MODEL_S3_HEAVY_REPEATS[1],
                waves=waves,
                loads=16,
                n_prefix="n",
            )
        else:
            model_total, _ = model_slopes(
                S3_MODEL,
                f"{mask}-c1",
                f"{mask}-c1",
                waves=waves,
                loads=16,
                n_prefix="n",
            )
        rel = model_total / hw_total - 1
        ok = abs(rel) <= STUDY3_GATE
        print(
            f"  {mask} N=16 consume=1: hw={hw_total:.2f} "
            f"model={model_total:.2f} {rel:+.2%} {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append(("Study3-c1", mask))

    print("\n== Study 4: asymmetric cross-wave return ordering")
    for mask in ("0x11", "0x03", "0x05"):
        waves = int(mask, 16).bit_count()
        for b in (1, 4):
            entry = ref["study4"][mask][str(b)]
            hw_total, hw_wait = entry["total"], entry["wait"]
            model_total, model_wait = model_slopes(
                S4_MODEL,
                f"{mask}-b{b}",
                f"{mask}-b{b}",
                waves=waves,
                loads=b,
                n_prefix="n",
            )
            rel_t = model_total / hw_total - 1
            rel_w = model_wait / hw_wait - 1
            ok = abs(rel_t) <= STUDY4_GATE and abs(rel_w) <= STUDY4_WAIT_GATE
            print(
                f"  {mask} N={b}: total hw={hw_total:.2f} model={model_total:.2f} "
                f"{rel_t:+.2%} wait hw={hw_wait:.2f} model={model_wait:.2f} "
                f"{rel_w:+.2%} {'PASS' if ok else 'FAIL'}"
            )
            if not ok:
                failures.append(("Study4", mask, b))

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(" ", failure)
        return 1
    print("\nAll gated load-use cells passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
