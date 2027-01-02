#!/usr/bin/env python3
"""Central runner for gfx1151 microkernel timing gates.

The hardware baselines are stored as compact tracked references under
timing_gates/references/. Raw hardware logs from calibration are not required.
Each selected probe builds its simulator probe from this repo, regenerates the
model sweep into a temporary/work directory, and compares against the tracked
baseline.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
MANIFESTS = os.path.join(HERE, "manifests")
REFERENCES = os.path.join(HERE, "references")
ALL_PROBES = (
    "lds",
    "wmma",
    "load-use",
    "issue-scale",
    "wmma-hazard",
    "vmem-burst",
    "load-wmma",
    "cache-hierarchy-bw",
    "launch-epilogue-valu",
    "mm-fp16",
    "attn-pipe",
)
PROBE_TARGETS = {
    "lds": "./amd/tests/deterministic/gfx1151/lds_fragment_probe",
    "wmma": "./amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler",
    "load-use": "./amd/tests/deterministic/gfx1151/load_use_delay_probe",
    "issue-scale": "./amd/tests/deterministic/gfx1151/issue_scale_probe",
    "wmma-hazard": "./amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe",
    "vmem-burst": "./amd/tests/deterministic/gfx1151/vmem_burst_port_probe",
    "load-wmma": "./amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler",
    "cache-hierarchy-bw": "./amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe",
    "launch-epilogue-valu": "./amd/tests/deterministic/gfx1151/launch_epilogue_valu_probe",
    "mm-fp16": "./amd/tests/deterministic/mm_fp16_gfx1151",
    "attn-pipe": "./amd/tests/deterministic/gfx1151/attn_pipe_probe",
}
FATBIN_SPECS = {
    "lds": [
        (
            "amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build/lds_fragment_probe.cuda.o",
                "amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build/lds_fragment_probe_cu.cuda.o",
            ],
        ),
    ],
    "wmma": [
        (
            "amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/wmma_dualwave_scheduler/hip/build/wmma_dualwave_scheduler.cuda.o"
            ],
        ),
    ],
    "load-use": [
        (
            "amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/load_use_delay_probe/hip/build/load_use_delay_probe.cuda.o"
            ],
        ),
    ],
    "issue-scale": [
        (
            "amd/tests/deterministic/gfx1151/issue_scale_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/issue_scale_probe/hip/build/issue_scale_probe.cuda.o"
            ],
        ),
    ],
    "wmma-hazard": [
        (
            "amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/wmma_hazard_and_vgpr_probe/hip/build/wmma_hazard_and_vgpr_probe.cuda.o"
            ],
        ),
    ],
    "vmem-burst": [
        (
            "amd/tests/deterministic/gfx1151/vmem_burst_port_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/vmem_burst_port_probe/hip/build/vmem_burst_port_probe.cuda.o"
            ],
        ),
    ],
    "load-wmma": [
        (
            "amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/load_wmma_dualwave_scheduler/hip/build/load_wmma_dualwave_scheduler.cuda.o"
            ],
        ),
    ],
    "cache-hierarchy-bw": [
        (
            "amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/cache_hierarchy_bw_probe/hip/build/cache_hierarchy_bw_probe.cuda.o"
            ],
        ),
    ],
    "launch-epilogue-valu": [
        (
            "amd/tests/deterministic/gfx1151/launch_epilogue_valu_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/launch_epilogue_valu_probe/hip/build/launch_epilogue_valu_probe.cuda.o"
            ],
        ),
    ],
    "mm-fp16": [],
    "attn-pipe": [
        (
            "amd/tests/deterministic/gfx1151/attn_pipe_probe/hip/build.sh",
            [
                "amd/tests/deterministic/gfx1151/attn_pipe_probe/hip/build/attn_pipe_probe.cuda.o"
            ],
        ),
    ],
}
REPEATS = (32, 96)
LDS_MULTI_WGP_REPEATS = (16, 48)


def ensure_fatbins(probes):
    for probe in probes:
        for script, outputs in FATBIN_SPECS[probe]:
            missing = [
                p for p in outputs if not os.path.exists(os.path.join(REPO_ROOT, p))
            ]
            if not missing:
                continue
            script_path = os.path.join(REPO_ROOT, script)
            print(f"[build] missing {missing[0]}. Running {script}", flush=True)
            subprocess.run(["bash", script_path], cwd=REPO_ROOT, check=True)


def build_probe_binary(probe, bin_dir):
    out = os.path.join(bin_dir, f"{probe.replace('-', '_')}_model")
    subprocess.run(
        ["go", "build", "-o", out, PROBE_TARGETS[probe]], cwd=REPO_ROOT, check=True
    )
    return out


def load_manifest(name):
    with open(os.path.join(MANIFESTS, name)) as f:
        return json.load(f)["cases"]


def load_fatbin_object(relative_path):
    return os.path.join(REPO_ROOT, relative_path)


def base_cmd(binary, args, metric, log, extra=None):
    cmd = [binary, "-timing", "-gpu", "gfx1151", "-disable-rtm", "-arch", "rdna35"]
    cmd += args
    if "-report-all" not in cmd:
        cmd += ["-report-all"]
    if extra:
        cmd += extra
    cmd += ["-metric-file-name", metric]
    return cmd, log


def lds_tasks(binary, work_dir):
    root = os.path.join(work_dir, "lds-fragment-validation")
    matrix_dir = os.path.join(root, "model-matrix")
    burst_dir = os.path.join(root, "model-burst")
    os.makedirs(matrix_dir, exist_ok=True)
    os.makedirs(burst_dir, exist_ok=True)
    wgp = load_fatbin_object(
        "amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build/lds_fragment_probe.cuda.o"
    )
    cu = load_fatbin_object(
        "amd/tests/deterministic/gfx1151/lds_fragment_probe/hip/build/lds_fragment_probe_cu.cuda.o"
    )
    tasks = []
    for case in load_manifest("lds_model_matrix.json"):
        grid_x = 1
        if "-grid-x" in case["args"]:
            grid_x = int(case["args"][case["args"].index("-grid-x") + 1])
        reps = LDS_MULTI_WGP_REPEATS if grid_x > 1 else REPEATS
        for rep in reps:
            name = f"{case['name']}-n{rep}"
            out = os.path.join(matrix_dir, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            fatbin = cu if case.get("cu") else wgp
            cmd, log = base_cmd(
                binary, args, out, out + ".log", ["-fatbin-object", fatbin]
            )
            tasks.append((out + ".sqlite3", log, cmd))
    for case in load_manifest("lds_model_burst.json"):
        for rep in REPEATS:
            name = f"{case['name']}-n{rep}"
            out = os.path.join(burst_dir, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(
                binary, args, out, out + ".log", ["-fatbin-object", wgp]
            )
            tasks.append((out + ".sqlite3", log, cmd))
    return root, tasks


def wmma_tasks(binary, work_dir):
    root = os.path.join(work_dir, "wmma-dualwave-validation")
    tasks = []
    for case in load_manifest("wmma_models.json"):
        out_dir = os.path.join(root, case["dir"])
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, case["name"])
        cmd, log = base_cmd(binary, case["args"], out + ".sqlite3", out + ".log")
        tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def load_use_tasks(binary, work_dir):
    root = os.path.join(work_dir, "load-use-validation")
    tasks = []
    # Single-WGP low-traffic load-use runs on Strix Halo sit in the ~1600 MHz
    # FCLK DPM state (measured 1579-1668 MHz via amd-smi vs 1912-2133 MHz under
    # sustained multi-WGP fabric load. Matches cache-hierarchy-bw 1a_mall_4m_fclk1600).
    for case in load_manifest("load_use_models.json"):
        out_dir = os.path.join(root, case["dir"])
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, case["name"])
        cmd, log = base_cmd(
            binary,
            case["args"],
            out + ".sqlite3",
            out + ".log",
            ["-gfx1151-fclk-mhz", "1600"],
        )
        tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def issue_scale_tasks(binary, work_dir):
    root = os.path.join(work_dir, "issue-scale-validation")
    out_dir = os.path.join(root, "model-all")
    os.makedirs(out_dir, exist_ok=True)
    tasks = []
    for case in load_manifest("issue_scale_models.json"):
        out = os.path.join(out_dir, case["name"])
        cmd, log = base_cmd(binary, case["args"], out + ".sqlite3", out + ".log")
        tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def wmma_hazard_tasks(binary, work_dir):
    root = os.path.join(work_dir, "wmma-hazard-validation")
    os.makedirs(root, exist_ok=True)
    tasks = []
    for case in load_manifest("wmma_hazard_models.json"):
        for rep in case.get("repeats", REPEATS):
            name = f"{case['name']}-n{rep}"
            out = os.path.join(root, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(binary, args, out + ".sqlite3", out + ".log")
            tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def vmem_burst_tasks(binary, work_dir):
    root = os.path.join(work_dir, "vmem-burst-validation")
    os.makedirs(root, exist_ok=True)
    tasks = []
    for case in load_manifest("vmem_burst_models.json"):
        for rep in case.get("repeats", REPEATS):
            name = f"{case['name']}-n{rep}"
            out = os.path.join(root, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(binary, args, out + ".sqlite3", out + ".log")
            tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def load_wmma_tasks(binary, work_dir):
    root = os.path.join(work_dir, "load-wmma-validation")
    os.makedirs(root, exist_ok=True)
    tasks = []
    for case in load_manifest("load_wmma_models.json"):
        for rep in case.get("repeats", REPEATS):
            name = f"{case['name']}-n{rep}"
            out = os.path.join(root, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(binary, args, out + ".sqlite3", out + ".log")
            tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def cache_hierarchy_bw_tasks(binary, work_dir):
    root = os.path.join(work_dir, "cache-hierarchy-bw-validation")
    os.makedirs(root, exist_ok=True)
    tasks = []
    for case in load_manifest("cache_hierarchy_bw_models.json"):
        for rep in case["repeats"]:
            name = f"{case['name']}-n{rep}"
            out = os.path.join(root, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(binary, args, out + ".sqlite3", out + ".log")
            tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def launch_epilogue_valu_tasks(binary, work_dir):
    root = os.path.join(work_dir, "launch-epilogue-valu-validation")
    os.makedirs(root, exist_ok=True)
    tasks = []
    for case in load_manifest("launch_epilogue_valu_models.json"):
        for rep in case["repeats"]:
            name = f"{case['name']}-n{rep}"
            out = os.path.join(root, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(binary, args, out + ".sqlite3", out + ".log")
            tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


def resolve_mm_fp16_hsaco(work_dir):
    env_path = os.environ.get("MGPUSIM_MM_FP16_HSACO")
    if env_path:
        if os.path.exists(env_path):
            return env_path
        raise RuntimeError(f"MGPUSIM_MM_FP16_HSACO not found: {env_path}")
    feather_root = os.path.expanduser("~/feather-ops")
    host_obj = None
    if os.path.isdir(feather_root):
        for dirpath, _, filenames in os.walk(feather_root):
            if "hip_kernel_fp16.cu.o" in filenames:
                host_obj = os.path.join(dirpath, "hip_kernel_fp16.cu.o")
                break
    if not host_obj:
        return None
    out_path = os.path.join(work_dir, "mm_fp16.hsaco")
    if os.path.exists(out_path):
        return out_path
    data = open(host_obj, "rb").read()
    if data[:4] != b"\x7fELF":
        raise RuntimeError(f"{host_obj}: not an ELF file")
    e_shoff = struct.unpack("<Q", data[0x28:0x30])[0]
    e_shentsize = struct.unpack("<H", data[0x3A:0x3C])[0]
    e_shnum = struct.unpack("<H", data[0x3C:0x3E])[0]
    e_shstrndx = struct.unpack("<H", data[0x3E:0x40])[0]

    def section(idx):
        off = e_shoff + idx * e_shentsize
        return struct.unpack("<IIQQQQIIQQ", data[off : off + e_shentsize])

    str_off = section(e_shstrndx)[4]
    for idx in range(e_shnum):
        hdr = section(idx)
        start = str_off + hdr[0]
        if data[start : data.index(b"\0", start)] != b".hip_fatbin":
            continue
        blob = data[hdr[4] : hdr[4] + hdr[5]]
        elf_start = blob.find(b"\x7fELF")
        if elf_start < 0:
            raise RuntimeError(f"{host_obj}: no embedded ELF in .hip_fatbin")
        with open(out_path, "wb") as f:
            f.write(blob[elf_start:])
        return out_path
    raise RuntimeError(f"{host_obj}: .hip_fatbin section not found")


def mm_fp16_tasks(binary, work_dir):
    root = os.path.join(work_dir, "mm-fp16-validation")
    os.makedirs(root, exist_ok=True)
    hsaco = resolve_mm_fp16_hsaco(work_dir)
    if not hsaco:
        raise RuntimeError(
            "mm_fp16 HSACO not found (build ~/feather-ops or set MGPUSIM_MM_FP16_HSACO)"
        )
    tasks = []
    for case in load_manifest("mm_fp16_models.json"):
        out = os.path.join(root, case["name"])
        cmd = [
            binary,
            "-timing",
            "-gpu",
            "gfx1151",
            "-disable-rtm",
            f"-hsaco={hsaco}",
        ] + case["args"] + [f"-metric-file-name={out}"]
        tasks.append((out + ".sqlite3", out + ".log", cmd))
    return root, tasks


def attn_pipe_tasks(binary, work_dir):
    root = os.path.join(work_dir, "attn-pipe-validation")
    os.makedirs(root, exist_ok=True)
    tasks = []
    for case in load_manifest("attn_pipe_models.json"):
        for rep in case["repeats"]:
            name = f"{case['name']}-n{rep}"
            out = os.path.join(root, name)
            args = [a.replace("__REPEAT__", str(rep)) for a in case["args"]]
            cmd, log = base_cmd(binary, args, out + ".sqlite3", out + ".log")
            tasks.append((out + ".sqlite3.sqlite3", log, cmd))
    return root, tasks


TASKS = {
    "lds": lds_tasks,
    "wmma": wmma_tasks,
    "load-use": load_use_tasks,
    "issue-scale": issue_scale_tasks,
    "wmma-hazard": wmma_hazard_tasks,
    "vmem-burst": vmem_burst_tasks,
    "load-wmma": load_wmma_tasks,
    "cache-hierarchy-bw": cache_hierarchy_bw_tasks,
    "launch-epilogue-valu": launch_epilogue_valu_tasks,
    "mm-fp16": mm_fp16_tasks,
    "attn-pipe": attn_pipe_tasks,
}
COMPARATORS = {
    "lds": ("compare_lds_fragment.py", "MGPUSIM_LDS_MODEL_ROOT"),
    "wmma": ("compare_wmma_pmc.py", "MGPUSIM_WMMA_MODEL_ROOT"),
    "load-use": ("compare_load_use.py", "MGPUSIM_LOAD_USE_MODEL_ROOT"),
    "issue-scale": ("compare_issue_scale.py", "MGPUSIM_ISSUE_MODEL_ROOT"),
    "wmma-hazard": ("compare_wmma_hazard.py", "MGPUSIM_WMMA_HAZARD_MODEL_ROOT"),
    "vmem-burst": ("compare_vmem_burst.py", "MGPUSIM_VMEM_BURST_MODEL_ROOT"),
    "load-wmma": ("compare_load_wmma.py", "MGPUSIM_LOAD_WMMA_MODEL_ROOT"),
    "cache-hierarchy-bw": ("compare_cache_hierarchy_bw.py", "MGPUSIM_CHBW_MODEL_ROOT"),
    "launch-epilogue-valu": ("compare_launch_epilogue_valu.py", "MGPUSIM_LEV_MODEL_ROOT"),
    "mm-fp16": ("compare_mm_fp16.py", "MGPUSIM_MM_FP16_MODEL_ROOT"),
    "attn-pipe": ("compare_attn_pipe.py", "MGPUSIM_ATTN_PIPE_MODEL_ROOT"),
}
REFERENCE_FILES = {
    "lds": "lds_fragment.json",
    "wmma": "wmma_pmc.json",
    "load-use": "load_use.json",
    "issue-scale": "issue_scale.json",
    "wmma-hazard": "wmma_hazard.json",
    "vmem-burst": "vmem_burst.json",
    "load-wmma": "load_wmma.json",
    "cache-hierarchy-bw": "cache_hierarchy_bw.json",
    "launch-epilogue-valu": "launch_epilogue_valu.json",
    "mm-fp16": "mm_fp16.json",
    "attn-pipe": "attn_pipe.json",
}


def estimate_task_cost(probe, task):
    """Estimate relative simulation runtime so heavy stragglers start first."""
    _, log, cmd = task
    def flag_int(names, default=1):
        for name in names:
            if name in cmd:
                idx = cmd.index(name)
                if idx + 1 < len(cmd):
                    try:
                        return int(cmd[idx + 1], 0)
                    except ValueError:
                        pass
        return default

    grid_x = flag_int(["-grid-x"], 1)
    wg_x = flag_int(["-wg-x"], 256)
    rep = flag_int(["-repeat-groups", "-repeat"], 1)
    warm = flag_int(["-warmup-groups"], 0)
    cost = grid_x * max(1, wg_x // 32) * max(1, rep + warm)
    if "ch_tile_reuse_2d_kernel" in cmd:
        cost *= 500
    elif any("lev_dealloc_" in a for a in cmd):
        cost *= 150
    elif any("lev_mwg_" in a for a in cmd):
        cost *= 40
    elif "ch_copy_b128_kernel" in cmd or "ch_store_b128_strided_kernel" in cmd:
        cost *= 30
    elif "ch_store_b128_nowait_kernel" in cmd or "ch_stream_read_b128" in cmd:
        cost *= 15
    elif "fp65536" in log or "fp8192" in log:
        cost *= 80
    elif probe == "mm-fp16":
        cost = 500000
        if "256x128_k256" in log or "128x256_k256" in log or "256x256" in log or "ragged_1040" in log:
            cost = 2000000
    elif probe in ("wmma", "load-wmma"):
        cost *= 4
    return cost


def run_one(probe, task, reuse):
    metric, log, cmd = task
    if reuse and os.path.exists(metric) and os.path.exists(log):
        return probe, log, 0
    with open(log, "w") as lf:
        p = subprocess.run(
            cmd, check=False, stdout=lf, stderr=subprocess.STDOUT, timeout=300
        )
    return probe, log, p.returncode


def generate_all_probes(probes, binaries, work_dir, jobs, reuse):
    roots = {}
    all_pending = []
    total_cases = 0
    for probe in probes:
        root, tasks = TASKS[probe](binaries[probe], work_dir)
        roots[probe] = root
        total_cases += len(tasks)
        for metric, log, _ in tasks:
            if not reuse:
                for p in (metric, log):
                    if os.path.exists(p):
                        os.remove(p)
        if reuse:
            pending = [
                t for t in tasks if not (os.path.exists(t[0]) and os.path.exists(t[1]))
            ]
        else:
            pending = tasks
        for t in pending:
            all_pending.append((estimate_task_cost(probe, t), probe, t))

    all_pending.sort(key=lambda item: item[0], reverse=True)
    print(
        f"[all] model sweep across {len(probes)} probe(s): "
        f"{total_cases} cases, {len(all_pending)} to run ({jobs} workers, longest-first)",
        flush=True,
    )
    bad = {}
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [
            ex.submit(run_one, probe, task, reuse)
            for _, probe, task in all_pending
        ]
        for fut in concurrent.futures.as_completed(futs):
            probe, log, rc = fut.result()
            done += 1
            if rc:
                bad[probe] = bad.get(probe, 0) + 1
                print(
                    f"[{probe}] model case failed: {log} (rc={rc})",
                    flush=True,
                )
            if done % 200 == 0 or done == len(all_pending):
                print(
                    f"[all] {done}/{len(all_pending)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    if bad:
        detail = ", ".join(f"{p}:{n}" for p, n in sorted(bad.items()))
        raise RuntimeError(f"model cases failed: {detail}")
    return roots


def run_comparator(probe, model_root):
    script, env_var = COMPARATORS[probe]
    reference = os.path.join(REFERENCES, REFERENCE_FILES[probe])
    if not os.path.exists(reference):
        raise RuntimeError(f"missing tracked reference: {reference}")
    env = os.environ.copy()
    env[env_var] = model_root
    ref_env = {
        "lds": "MGPUSIM_LDS_REFERENCE",
        "wmma": "MGPUSIM_WMMA_REFERENCE",
        "load-use": "MGPUSIM_LOAD_USE_REFERENCE",
        "issue-scale": "MGPUSIM_ISSUE_REFERENCE",
        "wmma-hazard": "MGPUSIM_WMMA_HAZARD_REFERENCE",
        "vmem-burst": "MGPUSIM_VMEM_BURST_REFERENCE",
        "load-wmma": "MGPUSIM_LOAD_WMMA_REFERENCE",
        "cache-hierarchy-bw": "MGPUSIM_CHBW_REFERENCE",
        "launch-epilogue-valu": "MGPUSIM_LEV_REFERENCE",
        "mm-fp16": "MGPUSIM_MM_FP16_REFERENCE",
        "attn-pipe": "MGPUSIM_ATTN_PIPE_REFERENCE",
    }[probe]
    env[ref_env] = reference
    print(f"\n===== {probe} timing gate =====", flush=True)
    p = subprocess.run(
        [sys.executable, os.path.join(HERE, script)], check=False, env=env
    )
    return p.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Run gfx1151 microkernel timing gates against tracked baselines."
    )
    parser.add_argument(
        "--probes",
        default="all",
        help=f'Comma-separated probes or "all": {", ".join(ALL_PROBES)}',
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Model output/work directory (default: temporary directory)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 8,
        help="Parallel model simulation workers",
    )
    parser.add_argument(
        "--reuse-models",
        action="store_true",
        help="Reuse existing model metrics in --work-dir instead of regenerating",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep the temporary work directory on exit",
    )
    args = parser.parse_args()

    if args.probes.strip().lower() == "all":
        probes = list(ALL_PROBES)
        all_mode = True
    else:
        probes = [p.strip() for p in args.probes.split(",") if p.strip()]
        all_mode = False
    unknown = [p for p in probes if p not in ALL_PROBES]
    if unknown:
        parser.error(f"unknown probe(s): {', '.join(unknown)}")

    own_work_dir = args.work_dir is None
    work_dir = args.work_dir or tempfile.mkdtemp(prefix="mgpusim-gfx1151-timing-gates-")
    os.makedirs(work_dir, exist_ok=True)
    print(f"work dir: {work_dir}", flush=True)
    if all_mode and "mm-fp16" in probes and resolve_mm_fp16_hsaco(work_dir) is None:
        print(
            "[mm-fp16] skipping: ~/feather-ops hip_kernel_fp16.cu.o not found "
            "(set MGPUSIM_MM_FP16_HSACO to enable)",
            flush=True,
        )
        probes.remove("mm-fp16")
    try:
        t_start = time.time()
        ensure_fatbins(probes)
        bin_dir = os.path.join(work_dir, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        binaries = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(probes), max(1, args.jobs))
        ) as ex:
            futs = {ex.submit(build_probe_binary, p, bin_dir): p for p in probes}
            for fut in concurrent.futures.as_completed(futs):
                p = futs[fut]
                binaries[p] = fut.result()
        print(
            f"[build] built {len(probes)} probe binary(ies) in {time.time() - t_start:.1f}s",
            flush=True,
        )
        roots = generate_all_probes(
            probes, binaries, work_dir, max(1, args.jobs), args.reuse_models
        )
        failed = []
        for probe in probes:
            rc = run_comparator(probe, roots[probe])
            print(f"[{probe}] result: {'PASS' if rc == 0 else 'FAIL'}", flush=True)
            if rc != 0:
                failed.append(probe)
        elapsed = time.time() - t_start
        if failed:
            print(
                f"\nTiming gates FAILED ({elapsed:.1f}s): {', '.join(failed)}",
                flush=True,
            )
            return 1
        print(
            f"\nAll requested timing gates passed ({elapsed:.1f}s): {', '.join(probes)}",
            flush=True,
        )
        return 0
    finally:
        if own_work_dir and not args.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
