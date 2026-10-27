#!/usr/bin/env python3
"""bf16_proj: Nsight Compute fast metrics on SEVERAL scored shapes of one candidate in ONE process.

h200/ncu.sh profiles one shape per process and pays a full import + prepare() each time (~30-40 s for the round-2
files: lsk load_inline, Triton, tinygemm2 JIT, PREC_GUARD). This tool imports / prepares once, captures one CUDA graph
per shape (judge-like: fresh input copied into static buffers, graph replay) and profiles every kernel node.

  python h200/candidates/bf16_proj/tools/ncu_multi.py --cand FILE --indices 0,10,20 [--problem bf16]
         [--out DIR] [--name NAME] [--kernel REGEX] [--iters 1] [--driver-only] [--post CSV --order JSON]

wrapper (default): runs ncu on this script in --driver mode with ncu.sh's fast metric set (bytes, DRAM/SM throughput,
  occupancy, registers, tensor-pipe activity, the full warp-stall breakdown incl. no_instruction = instruction fetch),
  --cache-control all (every kernel starts with a cold L2, like the judge's first kernel of a replay),
  --clock-control none (setup.sh locks 1980 MHz), --graph-profiling node, --profile-from-start off.
  Exports the raw CSV, splits it per shape (each shape's profiler range starts with a torch.cuda._sleep marker
  kernel, `spin_kernel`), prints a per-shape table + h200/ncu_summary.py's table and METRIC lines.
  Exit 0 ok, 3 ncu missing / counters blocked (run_all records "skipped"), 1 error.
--driver-only: the same process without ncu (local plumbing test: imports, prepare, graphs, ranges).
--post CSV --order JSON: only the per-shape split / table of an existing export (re-analysis at home).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

H200 = Path(__file__).resolve().parents[3]
REPO = H200.parent
MARK = "spin_kernel"  # torch.cuda._sleep's kernel: at::cuda::(anonymous namespace)::spin_kernel(long)
STALLS = ("barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle "
          "membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle "
          "wait").split()
FAST = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__warps_active.avg.pct_of_peak_sustained_active", "launch__registers_per_thread", "launch__grid_size",
        "launch__block_size", "launch__shared_mem_per_block_dynamic", "launch__shared_mem_per_block_static",
        "launch__occupancy_limit_registers", "launch__waves_per_multiprocessor", "lts__t_sector_hit_rate.pct",
        "sm__inst_executed.sum", "smsp__cycles_active.avg",
        "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__inst_executed_pipe_tensor_op_gmma.sum"] + [
    f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio" for s in STALLS]
CORE = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed", "launch__registers_per_thread",
        "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"]
LAYER_SHORT = {"qkv_gate": "qkv", "o": "o", "pooler": "poo", "unpooler": "unp", "router": "rou"}


def short_label(lab: str) -> str:
    m = re.search(r"layer=(\w+).*\bm=(\d+)", lab)
    return f"{LAYER_SHORT.get(m.group(1), m.group(1))}{m.group(2)}" if m else re.sub(r"\W+", "_", lab)[:24]


# ------------------------------------------------------------------------------------------------ driver (profiled)
def driver(a) -> int:
    sys.path.insert(0, str(H200))
    import torch

    import replica_core as rc
    path = Path(a.cand).resolve()
    problem = a.problem
    if problem is None:
        m = re.match(r"#\s*okc:\s*problem=(\S+)", path.read_text().splitlines()[0])
        problem = m.group(1) if m else "bf16"
    env = rc.gpu_env()
    prob = rc.Problem(problem, small_weights=env["mem_gb"] < 40)
    scored = prob.scored()
    idxs = [int(i) for i in a.indices.split(",") if i.strip()]
    t0 = time.time()
    weights = prob.make_weights(scored) if prob.has_weights else None
    side = rc.Side("submission", path, "submission", prob, weights, rc.sandbox_dir("okc_ncum_"), clone_weights=False)
    print(f"[ncu_multi] {env['gpu']} {path.name}: import {side.import_s:.1f}s prepare {side.prepare_s:.1f}s "
          f"(weights+import+prepare {time.time() - t0:.1f}s)", flush=True)
    graphs = []
    for i in idxs:
        case = scored[i]
        lab = rc.case_label(case)
        data = prob.make_input(case, rc.stable_seed(lab), weights)
        static = rc.clone_data(data)
        for _ in range(a.warmup):
            side.call(static)
        torch.cuda.synchronize()
        g, _ = rc.capture(lambda s=static: side.call(s))
        graphs.append((i, lab, g, static))
    timer = rc.Timer(flush_mb=512, gate_us=0)
    cudart = torch.cuda.cudart()
    order = []
    for it in range(a.iters):
        for i, lab, g, _ in graphs:
            timer.flush()
            torch.cuda.synchronize()
            cudart.cudaProfilerStart()
            torch.cuda._sleep(64)  # marker kernel: opens this shape's segment in the ncu export
            g.replay()
            torch.cuda.synchronize()
            cudart.cudaProfilerStop()
            order.append({"iter": it, "index": i, "label": lab, "short": short_label(lab)})
    torch.cuda.synchronize()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.order.json").write_text(json.dumps(order, indent=1))
    print(f"[ncu_multi] {len(order)} ranges ({len(idxs)} shapes x {a.iters}) -> {out / (a.name + '.order.json')}",
          flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ post-processing
def _f(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def split_rows(rows: list[dict], order: list[dict]) -> list[tuple[dict, list[dict]]]:
    """ncu result rows (launch order) -> [(range info, kernel rows)]: a marker row opens each range."""
    segs, cur = [], None
    for r in sorted(rows, key=lambda r: int(_f(r.get("ID")) or 0)):
        if MARK in r.get("Kernel Name", ""):
            cur = []
            segs.append(cur)
        elif cur is not None:
            cur.append(r)
    if len(segs) != len(order):
        print(f"[ncu_multi] WARNING: {len(segs)} marker segments vs {len(order)} ranges in the order file "
              f"(--kernel regex must match '{MARK}'); mapping the first {min(len(segs), len(order))}")
    return list(zip(order, segs))


def row_summary(r: dict) -> dict:
    stalls = {s: _f(r.get(f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio")) for s in STALLS}
    stalls = {k: v for k, v in stalls.items() if v is not None}
    tot = sum(stalls.values()) or None
    dur = _f(r.get("gpu__time_duration.sum"))
    rd = _f(r.get("dram__bytes_read.sum"))
    tp = _f(r.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"))
    if tp is None:
        tp = _f(r.get("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"))
    def dims(v):  # "(144, 1, 1)" -> "144"; "(16, 8, 1)" -> "16x8"
        p = [x for x in re.sub(r"[()\s]", "", str(v or "")).split(",") if x]
        while len(p) > 1 and p[-1] == "1":
            p.pop()
        return "x".join(p) or None

    return {"kernel": r.get("Kernel Name", "?"), "grid": dims(r.get("Grid Size") or r.get("launch__grid_size")),
            "block": dims(r.get("Block Size") or r.get("launch__block_size")),
            "regs": r.get("launch__registers_per_thread"),
            "dur_us": dur / 1e3 if dur else None, "dram_read_mb": rd / 2 ** 20 if rd is not None else None,
            "dram_tbps": rd / dur / 1e3 if rd and dur else None,
            "dram_pct": _f(r.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")),
            "sm_pct": _f(r.get("sm__throughput.avg.pct_of_peak_sustained_elapsed")),
            "occ_pct": _f(r.get("sm__warps_active.avg.pct_of_peak_sustained_active")),
            "tensor_pct": tp, "gmma_inst": _f(r.get("sm__inst_executed_pipe_tensor_op_gmma.sum")),
            "waves": _f(r.get("launch__waves_per_multiprocessor")),
            "noinst": stalls.get("no_instruction"),
            "noinst_share": (stalls.get("no_instruction") or 0) / tot if tot else None,
            "top_stalls": " ".join(f"{k}:{v:.2f}" for k, v in sorted(stalls.items(), key=lambda kv: -kv[1])[:3])}


def post(csv_path: Path, order_path: Path, out_csv: Path | None) -> int:
    sys.path.insert(0, str(H200))
    from ncu_summary import read_ncu_raw
    rows = read_ncu_raw(csv_path)
    if not rows:
        print(f"[ncu_multi] no kernel rows in {csv_path}")
        return 1
    order = json.loads(order_path.read_text())
    table = []
    for info, krows in split_rows(rows, order):
        for k, r in enumerate(krows):
            s = row_summary(r)
            table.append({"iter": info["iter"], "index": info["index"], "shape": info["short"], "node": k, **s})
    if out_csv and table:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)

    def g(x, fmt):
        return format(x, fmt) if isinstance(x, (int, float)) else "-"

    print(f"{'shape':<7} {'n':>1} {'kernel':<40} {'us':>6} {'rdMB':>6} {'TB/s':>5} {'dram%':>5} {'sm%':>5} "
          f"{'tens%':>5} {'occ%':>5} {'grid':>6} {'regs':>4} {'noinst':>6} {'ni%':>4}  top stalls")
    for t in table:
        if t["iter"] != 0:
            continue
        print(f"{t['shape']:<7} {t['node']:>1} {t['kernel'][:40]:<40} {g(t['dur_us'], '6.2f')} "
              f"{g(t['dram_read_mb'], '6.1f')} {g(t['dram_tbps'], '5.2f')} {g(t['dram_pct'], '5.1f')} "
              f"{g(t['sm_pct'], '5.1f')} {g(t['tensor_pct'], '5.1f')} {g(t['occ_pct'], '5.1f')} "
              f"{str(t['grid'] or '-')[:6]:>6} {str(t['regs'] or '-'):>4} {g(t['noinst'], '6.2f')} "
              f"{g(100 * t['noinst_share'] if t['noinst_share'] is not None else None, '4.0f')}  {t['top_stalls']}")
    per = {}
    for t in table:
        if t["iter"] == 0:
            p = per.setdefault(t["shape"], {"us": 0.0, "main": None})
            p["us"] += t["dur_us"] or 0.0
            if p["main"] is None or (t["dur_us"] or 0) > (p["main"]["dur_us"] or 0):
                p["main"] = t
    print("METRIC ncu_multi_shapes=%d ncu_multi_kernels=%d" % (len(per), sum(1 for t in table if t["iter"] == 0)))
    for sh, p in per.items():
        m = p["main"]
        parts = [f"ncu_{sh}_us={p['us']:.2f}"]
        if m and m.get("dram_tbps") is not None:
            parts.append(f"ncu_{sh}_tbps={m['dram_tbps']:.2f}")
        if m and m.get("noinst_share") is not None:
            parts.append(f"ncu_{sh}_noinst_pct={100 * m['noinst_share']:.1f}")
        print("METRIC " + " ".join(parts))
    return 0


# ------------------------------------------------------------------------------------------------ wrapper (runs ncu)
def find_ncu() -> str | None:
    c = os.environ.get("OKC_NCU")
    if c and os.access(c, os.X_OK):
        return c
    c = shutil.which("ncu")
    if c:
        return c
    for pat in ("/usr/local/cuda/bin/ncu", "/usr/local/cuda-*/bin/ncu", "/opt/nvidia/nsight-compute/*/ncu"):
        for c in sorted(glob.glob(pat), reverse=True):
            if os.access(c, os.X_OK):
                return c
    return None


def blocked(text: str) -> bool:
    return "ERR_NVGPUCTRPERM" in text or "resource was unavailable" in text


def wrapper(a) -> int:
    ncu = find_ncu()
    if not ncu:
        print("ncu_multi: ncu not found")
        return 3
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = out / f"{a.name}.fast"
    log = out / f"{a.name}.fast.log"
    regex = a.kernel if a.kernel in (".*", "") else f"{MARK}|{a.kernel}"
    drv = [sys.executable, str(Path(__file__).resolve()), "--driver", "--cand", a.cand, "--indices", a.indices,
           "--iters", str(a.iters), "--out", str(out), "--name", a.name] + (["--problem", a.problem] if a.problem else [])
    common = [ncu, "--profile-from-start", "off", "--target-processes", "all", "--clock-control", a.clock,
              "--cache-control", "all", "--graph-profiling", "node", "--kernel-name", f"regex:{regex or '.*'}",
              "--kernel-name-base", "demangled", "--launch-count", str(400 * a.iters), "-f", "-o", str(rep)]
    print(f"ncu_multi: {ncu}; shapes {a.indices}; log {log}", flush=True)
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.run(common + ["--metrics", ",".join(FAST)] + drv, stdout=fh, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    if blocked(text):
        print("ncu_multi: performance counters blocked (ERR_NVGPUCTRPERM / DCGM): need root / --cap-add SYS_ADMIN")
        return 3
    if rc != 0 and re.search(r"failed to find metric|invalid metric", text, re.I):
        print("ncu_multi: some fast metrics unsupported here; retrying with the core set", flush=True)
        with open(log, "a") as fh:
            rc = subprocess.run(common + ["--metrics", ",".join(CORE)] + drv, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        text = log.read_text(errors="replace")
    print(f"ncu_multi: ncu rc={rc} in {time.time() - t0:.0f}s", flush=True)
    for line in text.splitlines():
        if line.startswith("[ncu_multi]") or "==ERROR==" in line or "Traceback" in line:
            print("  " + line[:300])
    repf = Path(str(rep) + ".ncu-rep")
    if not repf.exists():
        print(f"ncu_multi: no report (rc={rc}); tail of {log}:")
        print("\n".join(text.splitlines()[-20:]))
        return 1
    raw = out / f"{a.name}.fast.csv"
    with open(raw, "w") as fh:
        subprocess.run([ncu, "-i", str(repf), "--csv", "--page", "raw", "--print-units", "base"], stdout=fh,
                       stderr=subprocess.DEVNULL)
    sizes = out / f"{a.name}.sass_sizes.csv"
    subprocess.run([sys.executable, str(H200 / "sass_sizes.py"), "--warm", "--names-from", str(raw), "--csv",
                    str(sizes)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    order = out / f"{a.name}.order.json"
    rc_post = post(raw, order, out / f"{a.name}.per_shape.csv") if order.exists() else 1
    print("\n# h200/ncu_summary.py (all kernel results, incl. markers; SASS sizes from the warm caches)")
    subprocess.run([sys.executable, str(H200 / "ncu_summary.py"), str(raw), "--elf", str(sizes), "--out",
                    str(out / f"{a.name}.summary.csv")])
    return 0 if rc == 0 and rc_post == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand")
    ap.add_argument("--problem", default=None)
    ap.add_argument("--indices", default="0")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--kernel", default=".*", help="extra kernel-name regex (the marker is always kept)")
    ap.add_argument("--clock", default="none", choices=["none", "base"])
    ap.add_argument("--out", default=str(H200 / "results" / "ncu_adhoc"))
    ap.add_argument("--name", default="multi")
    ap.add_argument("--driver", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--driver-only", action="store_true", help="run the profiled process without ncu (local test)")
    ap.add_argument("--post", default=None, help="existing raw CSV export: per-shape split only")
    ap.add_argument("--order", default=None, help="order JSON for --post")
    a = ap.parse_args()
    if a.post:
        return post(Path(a.post), Path(a.order), None)
    if not a.cand:
        ap.error("--cand required")
    if a.driver or a.driver_only:
        return driver(a)
    return wrapper(a)


if __name__ == "__main__":
    sys.exit(main())
