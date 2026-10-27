#!/usr/bin/env python3
"""Compare our board files with team vjeux's public files, one problem at a time, judge-style, on the H200.

For every file of a problem (ours + the vjeux copy in h200/vjeux_cmp/vjeux/):

  1. a SEPARATE subprocess imports it and runs prepare() on reference.generate_weights (prepare state is large;
     decode prepare alone can hold >100 GiB, so two files never share a process), recording import / prepare time;
  2. every scored shape is timed the way the judge times it: kernel_fn captured as one CUDA graph, replayed with a
     256 MB cold-L2 flush (by read) right before each replay and a 300 us spin gate first, event-timed; the shape's
     time is the median of N >= 40 replays minus the measured replay overhead (2*one - two, as okc does);
  3. the numerics of every shape are checked through the problem's own reference.py (the first and the last replay),
     so a file that is fast but wrong is visible immediately;
  4. for 2-3 representative shapes (smallest / mid / largest scored) one graph replay is traced with torch.profiler
     (CUPTI): every kernel launched per call with duration, launch count and grid/block/registers/smem.

The parent process holds no GPU memory; it spawns one worker per file and merges the worker JSONs into
results/<problem>.json plus a human table results/<problem>.md. summarize.py folds all problems into RESULTS.md.

usage (repo root; the VM side runs it under h200/remote_dev.sh queue):
  python3 h200/vjeux_cmp/cmp.py --problem decode            # decode | moe | attention | prefill | bf16
  python3 h200/vjeux_cmp/cmp.py --problem moe --quick       # 3 shapes, 8 reps, 1 trace: a smoke test
  python3 h200/vjeux_cmp/cmp.py --problem decode --ncu      # timing+trace, then cmp_ncu.sh on the top kernels
  python3 h200/vjeux_cmp/cmp.py --problem decode --ncu-parse   # only fold cmp_ncu.sh's CSVs into the results
  python3 h200/vjeux_cmp/cmp.py --problem moe --files vjeux   # a subset of roles
  python3 h200/vjeux_cmp/cmp.py --list                      # the file registry

Options: [--reps N] [--flush-mb 256] [--output DIR] [--keep-partial] [--no-trace] [--worker ...] (internal).
Exit: 0 all files ok, 1 some file failed (recorded in the JSON; the other files still ran), 2 setup error.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import glob
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

CMP_DIR = Path(__file__).resolve().parent
REPO = CMP_DIR.parent.parent
H200 = REPO / "h200"
RESULTS = CMP_DIR / "results"
_DEFAULT_OUT = RESULTS
sys.path.insert(0, str(H200))

# ------------------------------------------------------------------------------------------------ registry
# role -> repo-relative file. "vjeux" is the reference side every other file is compared with.
PROBLEMS: dict[str, dict] = {
    "decode": {
        "track": "decode",
        "files": [
            ("ours-o11a", "problems/decode_layer/cand_o11a_cz_frozen.py"),
            ("ours-o12b", "problems/decode_layer/cand_o12b_frozen.py"),
            ("vjeux", "h200/vjeux_cmp/vjeux/muse_decode_layer.py"),
        ],
        "trace": [0, 2, 4],  # B1 sliding, B16 sliding, B32 sliding
    },
    "moe": {
        "track": "moe",
        "files": [
            ("ours-r19", "problems/moe_w4a16/cand_r19_fc.py"),
            ("ours-r20", "problems/moe_w4a16/r20/cand_r20_fc.py"),
            ("vjeux", "h200/vjeux_cmp/vjeux/muse_moe_w4a16.py"),
        ],
        "trace": [0, 2, 5],  # bs 1, bs 32, bs 256
    },
    "attention": {
        "track": "attention",
        "files": [
            ("ours-r12d", "problems/attention_decode/cand_r12_frozen_d.py"),
            ("vjeux", "h200/vjeux_cmp/vjeux/muse_attention_decode.py"),
        ],
        "trace": [0, 2, 4],  # B1 sliding, B16 sliding, B32 sliding
    },
    "prefill": {
        "track": "prefill",
        "files": [
            ("ours-r10f5", "problems/prefill_layer/r10/cand_r10_f5.py"),
            ("vjeux", "h200/vjeux_cmp/vjeux/muse_prefill_layer.py"),
        ],
        "trace": [0, 2, 5],  # 753 tok, 3012 tok, 16K sliding
    },
    "bf16": {
        "track": "bf16",
        "files": [
            ("ours-r12a", "dev/r12/cand_r12_a.py"),
            ("vjeux", "h200/vjeux_cmp/vjeux/muse_bf16_proj.py"),
        ],
        "trace": [0, 22, 28],  # m1 qkv_gate, m128 pooler, m256 unpooler
    },
}
ORDER = ["decode", "moe", "attention", "prefill", "bf16"]
REF_ROLE = "vjeux"

# Diagnostic switches that must stay off for a timed comparison (they add untimed GPU work / extra kernels).
# `..._MODES` / `..._VARIANTS` are parameter lists, not switches: only real flags are checked.
DIAG_RE = re.compile(r"^\s*([A-Za-z0-9_]*DIAG[A-Za-z0-9_]*)\s*=\s*([^#\n]*?)\s*(?:#.*)?$", re.M)
DIAG_OFF = {"false", "none", "()", "[]", "{}", "0", ""}
DIAG_CONFIG = ("_MODES", "_VARIANTS")

DEFAULT_REPS = 40
DEFAULT_FLUSH_MB = 256
GATE_US = 300.0


def diag_flags(path: Path) -> dict[str, str]:
    out = {}
    with contextlib.suppress(OSError):
        for name, val in DIAG_RE.findall(path.read_text(errors="replace")):
            out[name] = val.strip()
    return out


def diag_on(flags: dict[str, str]) -> list[str]:
    return [f"{k}={v}" for k, v in flags.items()
            if not k.endswith(DIAG_CONFIG) and v.strip().lower() not in DIAG_OFF]


def role_path(rel: str) -> Path:
    return (REPO / rel).resolve()


def sha256(path: Path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------ worker
def fmt_exc(e: BaseException, limit: int = 800) -> str:
    return "".join(traceback.format_exception_only(type(e), e)).strip()[:limit]


SM90A_HINTS = ("sm_90a", "compute_90a", "no kernel image is available", "unsupported gpu architecture",
               "is only supported on", "requires sm_90", "wgmma", "not supported on .target",
               "ptx assembly aborted", "tma is only supported", "sm90")


def classify(e: BaseException) -> str:
    txt = fmt_exc(e, 200_000).lower()  # build errors put the ptxas lines far below the first line
    if any(h in txt for h in SM90A_HINTS):
        return "sm_90a_only"
    return "failed"


def trace_kernels(torch, g, timer, out_json: Path) -> dict:
    """One graph replay under torch.profiler after a cold-L2 flush: per-kernel us/call, launches/call, grid/block."""
    from torch.profiler import ProfilerActivity, profile
    timer.flush()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out_json))
    data = json.loads(out_json.read_text())
    agg: dict[str, dict] = {}
    memcpy_us = 0.0
    for e in data.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        dur = float(e.get("dur") or 0.0)
        if cat in ("gpu_memcpy", "gpu_memset"):
            memcpy_us += dur
            continue
        if cat != "kernel":
            continue
        name = e.get("name") or "?"
        a = e.get("args") or {}
        grid = a.get("grid")
        block = a.get("block")
        row = agg.setdefault(name, {"name": name, "calls": 0, "us": 0.0, "grid": None, "block": None,
                                    "regs": a.get("registers per thread"), "smem": a.get("shared memory"),
                                    "occupancy_pct": a.get("est. achieved occupancy %"), "grid_variants": set()})
        row["calls"] += 1
        row["us"] += dur
        if grid:
            row["grid_variants"].add(tuple(grid))
            if row["grid"] is None:
                row["grid"] = list(grid)
                row["block"] = list(block) if block else None
    kernels = []
    for r in agg.values():
        r = dict(r)
        r["us"] = round(r["us"], 3)
        r["grid_variants"] = len(r.pop("grid_variants")) or 1  # >1: the kernel launches with several grids
        kernels.append(r)
    kernels.sort(key=lambda r: -r["us"])
    return {"kernels": kernels, "kernel_us": round(sum(r["us"] for r in kernels), 3),
            "memcpy_us": round(memcpy_us, 3), "n_kernels": sum(r["calls"] for r in kernels),
            "n_distinct": len(kernels)}


def trace_json_path(role: str, idx: int) -> Path:
    d = RESULTS / "traces"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{role}__s{idx}.json"


def write_err_log(args, problem: str, role: str, e: BaseException) -> str:
    """Full traceback of a failed file beside the results (build errors are long; the JSON keeps 2 KB)."""
    try:
        d = RESULTS / "logs"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{problem}__{role}.err.txt"
        p.write_text(traceback.format_exc())
        return str(p.relative_to(REPO))
    except Exception:  # noqa: BLE001
        return ""


def run_worker(args) -> int:
    import torch  # noqa: F401  (imported here so --list / parent mode never touch CUDA)
    import replica_core as rc

    def _sigterm(signum, frame):
        raise KeyboardInterrupt("SIGTERM")

    signal.signal(signal.SIGTERM, _sigterm)
    problem, role, path = args.problem, args.role, Path(args.file).resolve()
    out = Path(args.out)
    reps = args.reps
    quick = args.quick
    summary = {"problem": problem, "role": role, "file": str(path), "sha256": sha256(path),
               "status": "running", "shapes": [], "reps": reps, "quick": quick,
               "diag_flags": diag_flags(path), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    summary["diag_on"] = diag_on(summary["diag_flags"])

    def checkpoint():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=1, default=str))
        tmp.replace(out)

    def log(*a):
        print(f"[{problem}/{role}]", *a, flush=True)

    checkpoint()
    shape_s = time.time()
    try:
        env = rc.gpu_env()
        summary["gpu"] = env
        small = args.small_weights == "yes" or (args.small_weights == "auto" and env["mem_gb"] < 40)
        prob = rc.Problem(args.problem, small_weights=small)
        summary["problem_name"] = prob.name
        summary["small_weights"] = small
        t0 = time.time()
        weights = prob.make_weights(prob.scored()) if prob.has_weights else None
        torch.cuda.synchronize()
        summary["weights_s"] = round(time.time() - t0, 2)
        log(f"{prob.name} gpu={env['gpu']} ({env['sms']} SMs) weights {summary['weights_s']}s "
            f"{'small' if small else 'full'}")
        try:
            side = rc.Side(role, path, "submission", prob, weights, rc.sandbox_dir("okc_cmp_"),
                           clone_weights=False)
        except Exception as e:  # noqa: BLE001 — capture failures (usually sm_90a-only code) and keep going
            summary.update(status=classify(e), import_s=round(time.time() - shape_s, 2),
                           error=fmt_exc(e, 2000), error_file=write_err_log(args, problem, role, e))
            log(f"IMPORT {summary['status']}: {summary['error'][:600]}")
            checkpoint()
            return 0
        summary.update(import_s=round(side.import_s, 2), prepare_s=round(side.prepare_s, 2),
                       uses_state=side.uses_state)
        log(f"import {side.import_s:.1f}s prepare {side.prepare_s:.1f}s"
            + ("  [prepare > 300 s: the judge would fail this]" if side.prepare_s > 300 else ""))

        timer = rc.Timer(flush_mb=args.flush_mb, gate_us=GATE_US, order="gate_flush", kind="read")
        ovd = timer.overhead(30)
        ov = ovd["overhead_ns"]
        summary["timer"] = {"flush_mb": args.flush_mb, "flush_kind": "read", "gate_us": GATE_US,
                            "order": "gate_flush", "overhead": ovd}
        log(f"timer: read flush {args.flush_mb} MB, gate {GATE_US:.0f} us, overhead {ov / 1e3:.2f} us")

        cases = prob.scored()
        pick = list(range(len(cases)))
        if quick:
            pick = [i for i in PROBLEMS[problem]["trace"] if i < len(cases)] or pick[:3]
        trace_idx = [i for i in PROBLEMS[problem]["trace"] if i in pick]

        for k, i in enumerate(pick):
            case = cases[i]
            lab = rc.case_label(case)
            t_shape = time.time()
            res = {"index": i, "label": lab, "case": {kk: vv for kk, vv in case.items() if not kk.startswith("_")},
                   "weight": case.get("weight", 1)}
            g = None
            try:
                d0 = prob.make_input(case, rc.stable_seed(lab), weights)
                so = rc.clone_data(d0)
                g, out_o = rc.capture(lambda: side.call(so))
                # a captured call is only recorded, not executed: one replay writes out_o before the first check
                g.replay()
                torch.cuda.synchronize()
                ok, msg = prob.check(d0, out_o, so, weights)
                res["check_eager"] = {"ok": bool(ok), "msg": str(msg)[:300]}
                runs = [timer.time_graph(g) for _ in range(reps)]
                ok2, msg2 = prob.check(d0, out_o, so, weights)
                res["check_replay"] = {"ok": bool(ok2), "msg": str(msg2)[:300]}
                net = stats(runs, ov)
                res.update(net)
                if not ok or not ok2:
                    res["status"] = "check_failed"
                else:
                    res["status"] = "pass"
                log(f"[{k + 1}/{len(pick)}] {lab}: {res['us']:.2f} us (raw {res['raw_median_us']:.2f}, "
                    f"min {res['min_us']:.2f}, sd {res['sd_us']:.2f}) "
                    + ("" if res["status"] == "pass" else "NUMERICS FAILED")
                    + f" [{time.time() - t_shape:.1f}s]")
            except Exception as e:  # noqa: BLE001
                res["status"] = classify(e)
                res["error"] = fmt_exc(e, 1500)
                log(f"[{k + 1}/{len(pick)}] {lab}: {res['status'].upper()} {res['error'][:400]}")
                summary["shapes"].append(res)
                checkpoint()
                if res["status"] == "sm_90a_only" and not any(s.get("status") == "pass" for s in summary["shapes"]):
                    log("sticky arch failure (the build itself is Hopper-only): not trying the other shapes")
                    summary["arch"] = "sm_90a_only"
                    break
                continue
            gc.collect()
            torch.cuda.empty_cache()
            summary["shapes"].append(res)
            checkpoint()

        # trace: representative shapes only
        if not args.no_trace:
            summary["trace"] = {}
            traced = [s for s in summary["shapes"] if s["index"] in trace_idx and s.get("us") is not None]
            for s in traced:
                case = cases[s["index"]]
                lab = s["label"]
                t_tr = time.time()
                try:
                    d0 = prob.make_input(case, rc.stable_seed(lab), weights)
                    so = rc.clone_data(d0)
                    g, _ = rc.capture(lambda: side.call(so))
                    tr = trace_kernels(torch, g, timer, trace_json_path(f"{problem}__{role}", s["index"]))
                    tr["replay_us"] = s["us"]
                    tr["label"] = lab
                    tr["top_share"] = (round(100 * tr["kernels"][0]["us"] / tr["kernel_us"], 1)
                                       if tr["kernels"] and tr["kernel_us"] else None)
                    tr["top"] = [r["name"] for r in tr["kernels"][:3]]
                    summary["trace"][str(s["index"])] = tr
                    log(f"trace {lab}: {tr['n_kernels']} kernels/call, {tr['n_distinct']} distinct, "
                        f"{tr['kernel_us']:.1f} us GPU of {s['us']:.1f} us [{time.time() - t_tr:.1f}s]")
                    for r in tr["kernels"][:5]:
                        log(f"   {r['us']:8.2f} us x{r['calls']:<3} grid {r['grid']} block {r['block']} {r['name'][:90]}")
                except Exception as e:  # noqa: BLE001
                    summary["trace"][str(s["index"])] = {"status": classify(e), "error": fmt_exc(e, 1000)}
                    log(f"trace {lab}: {summary['trace'][str(s['index'])]['status']} {fmt_exc(e, 300)}")
                gc.collect()
                torch.cuda.empty_cache()
            summary["trace_shapes"] = trace_idx

        ok_shapes = [s for s in summary["shapes"] if s.get("status") == "pass"]
        if ok_shapes and len(ok_shapes) == len(summary["shapes"]):
            summary["status"] = "ok"
        elif ok_shapes:
            summary["status"] = "check_failed"
        else:
            summary["status"] = "sm_90a_only" if any(s.get("status") == "sm_90a_only"
                                                     for s in summary["shapes"]) else "failed"
        summary["geomean_us"] = geomean([s["us"] for s in ok_shapes]) if ok_shapes else None
        summary["total_s"] = round(time.time() - shape_s, 1)
        checkpoint()
        log(f"done: {summary['status']}, geomean {summary['geomean_us']} us, {summary['total_s']}s")
        return 0
    except BaseException as e:  # noqa: BLE001 — never leave a half state: the parent reads this file
        status = "interrupted" if isinstance(e, KeyboardInterrupt) else classify(e)
        summary.update(status=status, error=fmt_exc(e, 2000), total_s=round(time.time() - shape_s, 1),
                       error_file=write_err_log(args, problem, role, e))
        with contextlib.suppress(Exception):
            checkpoint()
        log(f"ABORT {summary['status']}: {summary['error'][:800]}")
        return 0


def stats(runs: list[float], ov: float) -> dict:
    runs = sorted(runs)
    raw = statistics.median(runs)
    return {"runs_ns": runs, "raw_median_us": round(raw / 1e3, 3), "us": round((raw - ov) / 1e3, 3),
            "min_us": round((runs[0] - ov) / 1e3, 3), "p10_us": round((runs[max(0, len(runs) // 10)] - ov) / 1e3, 3),
            "sd_us": round((statistics.stdev(runs) if len(runs) > 1 else 0.0) / 1e3, 3),
            "n": len(runs)}


def geomean(vals) -> float | None:
    vals = [v for v in vals if v and v > 0]
    if not vals:
        return None
    return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 4)


# ------------------------------------------------------------------------------------------------ parent
def run_one(problem: str, role: str, rel: str, args, idx: int, n: int) -> dict:
    out = RESULTS / f"{problem}__{role}.json"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--problem", problem, "--role", role,
           "--file", str(role_path(rel)), "--out", str(out), "--reps", str(args.reps),
           "--flush-mb", str(args.flush_mb), "--small-weights", args.small_weights]
    if args.quick:
        cmd.append("--quick")
    if args.no_trace:
        cmd.append("--no-trace")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    print(f"\n==== [{idx}/{n}] {problem}/{role}: {rel} (own process) ====", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        tail.append(line)
        del tail[:-400]
        print(line, flush=True)
    rc_ = proc.wait()
    wall = round(time.time() - t0, 1)
    with contextlib.suppress(Exception):
        d = json.loads(out.read_text())
        d["wall_s"] = wall
        d["worker_rc"] = rc_
        out.write_text(json.dumps(d, indent=1, default=str))
        return d
    print(f"[{problem}/{role}] worker rc={rc_} wall={wall}s with no JSON; log tail:\n" + "\n".join(tail[-15:]))
    return {"problem": problem, "role": role, "file": rel, "status": "no_json", "worker_rc": rc_,
            "wall_s": wall, "error": "\n".join(tail[-8:]), "shapes": []}


def merge(problem: str, files: list[dict], args) -> dict:
    # a --files run must not drop the other roles measured earlier: keep them from the previous JSON
    jp = RESULTS / f"{problem}.json"
    if args.files and jp.exists():
        with contextlib.suppress(Exception):
            old = {f["role"]: f for f in json.loads(jp.read_text()).get("files", [])}
            new = {f["role"]: f for f in files}
            files = [new.get(role) or old[role] for role, _ in PROBLEMS[problem]["files"]
                     if role in new or role in old]
    ok = [f for f in files if f.get("status") == "ok"]
    ref = next((f for f in files if f["role"] == REF_ROLE and f.get("status") == "ok"), None)
    ref_by_label = {s["label"]: s for s in (ref or {}).get("shapes", []) if s.get("us") is not None}
    compare = {"ref": REF_ROLE if ref else None, "per_file": {}, "per_shape": {}}
    for f in files:
        if f["role"] == REF_ROLE or f.get("status") != "ok" or not ref_by_label:
            continue
        ratios, rows = [], {}
        for s in f.get("shapes", []):
            r = ref_by_label.get(s["label"])
            if not r or not s.get("us") or not r.get("us"):
                continue
            ratio = s["us"] / r["us"]  # > 1: ours is slower than vjeux on this shape
            rows[s["label"]] = round(ratio, 4)
            ratios.append(ratio)
        compare["per_file"][f["role"]] = {"geomean": geomean(ratios), "n": len(ratios), "shapes": rows,
                                          "weighted": weighted_ratio(f, ref)}
    first = files[0] if files else {}
    doc = {"problem": problem, "problem_name": first.get("problem_name"), "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "host": first.get("gpu", {}), "timer": first.get("timer", {}), "quick": bool(args.quick),
           "reps": args.reps, "files": files, "compare": compare}
    if args.ncu:
        ncu = run_ncu(problem, args)
        if ncu:
            doc["ncu"] = ncu
    RESULTS.mkdir(parents=True, exist_ok=True)
    jp = RESULTS / f"{problem}.json"
    jp.write_text(json.dumps(doc, indent=1, default=str))
    (RESULTS / f"{problem}.md").write_text(md_report(doc))
    print(f"\nwrote {jp.relative_to(REPO)} and {jp.with_suffix('.md').relative_to(REPO)}")
    return doc


def weighted_ratio(f: dict, ref: dict) -> float | None:
    """Judge-style: per load weight*us summed, ratio per load, geomean over loads (what the board speedup is built of)."""
    ref_by_label = {s["label"]: s for s in ref.get("shapes", [])}
    loads: dict[str, list[float]] = {}
    for s in f.get("shapes", []):
        r = ref_by_label.get(s["label"])
        if not r or not s.get("us") or not r.get("us"):
            continue
        w = s.get("weight", 1)
        a = loads.setdefault(s["case"].get("load", "?"), [0.0, 0.0])
        a[0] += w * s["us"]
        a[1] += w * r["us"]
    if not loads:
        return None
    return round(math.exp(sum(math.log(v[0] / v[1]) for v in loads.values()) / len(loads)), 4)


# ------------------------------------------------------------------------------------------------ ncu
NCU_METRICS = [
    "gpu__time_duration.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__inst_issued.avg.per_cycle_active",
    "launch__registers_per_thread", "launch__shared_mem_per_block_dynamic", "launch__grid_size",
    "launch__block_size",
]


def run_ncu(problem: str, args) -> dict | None:
    script = CMP_DIR / "cmp_ncu.sh"
    if not script.exists():
        print(f"[ncu] {script} missing")
        return None
    cmd = ["bash", str(script), "--problem", problem]
    if args.ncu_shapes:
        cmd += ["--shapes", args.ncu_shapes]
    if args.ncu_files:
        cmd += ["--files", args.ncu_files]
    print("\n==== ncu: " + " ".join(cmd) + " ====", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(REPO))
    print(f"[ncu] rc={p.returncode} in {time.time() - t0:.0f}s", flush=True)
    return parse_ncu(problem) if p.returncode == 0 else None


def parse_ncu(problem: str) -> dict | None:
    d = RESULTS / "ncu" / problem
    out = {}
    for path in sorted(glob.glob(str(d / "*.csv"))):
        name = Path(path).stem
        with contextlib.suppress(Exception):
            out[name] = summarize_ncu_csv(path)
    return out or None


def summarize_ncu_csv(path: str) -> dict:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return {}
    header = [h.strip() for h in rows[0]]
    body = [r for r in rows[1:] if len(r) == len(header)]

    def norm(h: str) -> str:
        return h.strip().split(" ")[0]  # ncu appends the unit / unit-of-measure after a space

    def num(v: str):
        v = v.strip().replace(",", "").replace("%", "")
        try:
            return float(v)
        except ValueError:
            return None

    ki = next((i for i, h in enumerate(header)
               if h.strip() in ("Kernel Name", "kernel_name", "Function Name")), None)
    stall_cols = [i for i, h in enumerate(header) if "warps_issue_stalled" in h and "per_issue_active" in h]
    out_rows = []
    for r in body:
        row = {"kernel": (r[ki] if ki is not None else "?"), "metrics": {}}
        for h, v in zip(header, r):
            n = norm(h)
            if n.startswith(("gpu__", "dram__", "sm__", "smsp__", "launch__", "lts__")):
                x = num(v)
                if x is not None:
                    row["metrics"][n] = x
        stalls = sorted(((num(r[i]) or 0.0, header[i]) for i in stall_cols), reverse=True)[:4]
        row["stalls"] = [{"reason": h.split("stalled_")[-1].split("_per_issue")[0], "val": round(v, 3)}
                         for v, h in stalls if v > 0]
        out_rows.append(row)
    return {"header": header, "rows": out_rows, "csv": path}


def _re_escape(name: str) -> str:
    """Escape for ncu --kernel-name regex: (ECMAScript): only the regex metacharacters."""
    out = []
    for ch in name:
        out.append("\\" + ch if ch in r".[](){}*+?|^$\\/" else ch)
    return "".join(out)


def shape_arg(case: dict) -> str:
    """A case dict back into TASK.md syntax ('batch 16, ctx 80000, layer sliding')."""
    return ", ".join(f"{k} {v}" for k, v in case.items()
                     if k not in ("load", "weight", "repeats", "seed") and not k.startswith("_"))


def ncu_plan(problem: str, args) -> int:
    """One line per (file, shape): role, shape index, TASK.md shape, kernel regex, launches/call, file."""
    path = RESULTS / f"{problem}.json"
    if not path.exists():
        print(f"ncu-plan: {path} missing — run cmp.py --problem {problem} first", file=sys.stderr)
        return 2
    doc = json.loads(path.read_text())
    roles = [r.strip() for r in args.ncu_files.split(",")] if args.ncu_files else None
    for f in doc["files"]:
        if roles and f["role"] not in roles:
            continue
        tr = f.get("trace") or {}
        if not tr:
            continue
        sorted_idx = [int(i) for i in sorted(tr, key=int)]
        if args.ncu_shapes:
            idxs = [int(i) for i in args.ncu_shapes.split(",") if i.strip()]
        else:
            idxs = [sorted_idx[0], sorted_idx[-1]] if len(sorted_idx) > 1 else sorted_idx
        cases = {s["index"]: s["case"] for s in f.get("shapes", [])}
        for i in idxs:
            t = tr.get(str(i))
            if not t or "kernels" not in t:
                continue
            ks = [k for k in t["kernels"] if k["us"] > 0][:args.ncu_top]
            if not ks:
                continue
            exact = "|".join(_re_escape(k["name"]) for k in ks)
            loose = "|".join(dict.fromkeys(_re_escape(k["name"].split("<")[0]) for k in ks))
            print("\t".join([f["role"], str(i), shape_arg(cases.get(i, {})), exact,
                             str(sum(k["calls"] for k in ks)), f["file"], loose]))
    return 0


# ------------------------------------------------------------------------------------------------ report
def short(name: str, n: int = 78) -> str:
    return name if len(name) <= n else name[:n - 3] + "..."


def md_report(doc: dict) -> str:
    files = doc["files"]
    ok = [f for f in files if f.get("status") == "ok"]
    ref = next((f for f in files if f["role"] == REF_ROLE and f.get("status") == "ok"), None)
    gpu = doc.get("host", {}) or {}
    L = [f"# {doc['problem']} — ours vs vjeux ({doc.get('problem_name', '')})", ""]
    L.append(f"{doc['generated']} · {gpu.get('gpu', '?')} ({gpu.get('sms', '?')} SMs, torch {gpu.get('torch', '?')})"
             f" · {doc['reps']} replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead"
             + (" · **QUICK**" if doc.get("quick") else ""))
    L.append("")
    L.append("Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). "
             "`w-geomean` is the judge shape: weighted sums per load, then geomean over loads.")
    L.append("")
    L.append("| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |")
    L.append("|---|---|---|---|---|---|---|---|")
    for f in files:
        cmp_ = doc["compare"]["per_file"].get(f["role"], {})
        L.append(f"| {f['role']} | `{Path(f['file']).name}` | {f.get('import_s', '')} | {f.get('prepare_s', '')} | "
                 f"{f.get('status')} | {f.get('geomean_us', '')} | {cmp_.get('geomean', '')} | "
                 f"{cmp_.get('weighted', '')} |")
    L.append("")
    for f in files:
        if f.get("status") not in ("ok",):
            L.append(f"**{f['role']}**: `{f['status']}` — {short(str(f.get('error', '')).splitlines()[-1], 240) if f.get('error') else ''}")
            L.append("")
        for name in f.get("diag_on") or []:
            L.append(f"**{f['role']}**: diagnostic flag left ON: `{name}` — timings are not comparable")
            L.append("")

    # per-shape table
    labels = []
    for f in ok:
        for s in f["shapes"]:
            if s["label"] not in labels:
                labels.append(s["label"])
    if ok:
        L.append("## Per-shape time (µs, net of replay overhead)")
        L.append("")
        head = "| shape | w | " + " | ".join(f["role"] for f in ok)
        if ref:
            head += " | " + " | ".join(f"{f['role']} / vjeux" for f in ok if f["role"] != REF_ROLE)
        L.append(head + " |")
        L.append("|" + "---|" * (2 + len(ok) + (len(ok) - 1 if ref else 0)))
        by_file = {f["role"]: {s["label"]: s for s in f["shapes"]} for f in ok}
        for lab in labels:
            w = next((by_file[f["role"]][lab].get("weight", 1) for f in ok if lab in by_file[f["role"]]), 1)
            cells = []
            for f in ok:
                s = by_file[f["role"]].get(lab)
                if not s:
                    cells.append("—")
                elif s.get("us") is None:
                    cells.append(s.get("status", "—"))
                else:
                    cells.append(f"{s['us']:.2f}" + ("" if s.get("status") == "pass" else " ⚠"))
            if ref:
                r = by_file[REF_ROLE].get(lab, {})
                for f in ok:
                    if f["role"] == REF_ROLE:
                        continue
                    s = by_file[f["role"]].get(lab, {})
                    cells.append(f"{s['us'] / r['us']:.3f}" if s.get("us") and r.get("us") else "—")
            L.append(f"| {lab} | {w} | " + " | ".join(cells) + " |")
        L.append("")

    # kernel lists
    tr = {f["role"]: f.get("trace", {}) for f in ok if f.get("trace")}
    labels = {f["role"]: {s["index"]: s["label"] for s in f.get("shapes", [])} for f in ok}
    if any(tr.values()):
        L.append("## Kernels per call (one graph replay, CUPTI)")
        L.append("")
        L.append("`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel "
                 "times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest "
                 "kernel's share of the traced GPU time.")
        L.append("")
        L.append("| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |")
        L.append("|---|---|---|---|---|---|---|---|")
        for role, shapes in tr.items():
            for idx, t in sorted(shapes.items(), key=lambda kv: int(kv[0])):
                if "kernels" not in t:
                    L.append(f"| {role} | {idx} | {t.get('status', '—')} | | | | | |")
                    continue
                top = t["kernels"][0] if t["kernels"] else {"name": "—", "us": 0}
                lab = t.get("label") or labels.get(role, {}).get(int(idx), str(idx))
                L.append(f"| {role} | {short(lab, 46)} | {t['n_kernels']} | {t['n_distinct']} | "
                         f"{t['kernel_us']:.2f} | {t.get('replay_us', 0):.2f} | {t.get('top_share') if t.get('top_share') is not None else (round(100 * top['us'] / t['kernel_us'], 1) if t.get('kernel_us') else '')}% | "
                         f"`{short(top['name'], 52)}` {top['us']:.2f} |")
        L.append("")
        # side-by-side top kernels for the middle trace shape of each file
        for idx in sorted({i for shapes in tr.values() for i in shapes}, key=int):
            per = {role: shapes[idx] for role, shapes in tr.items() if idx in shapes and "kernels" in shapes[idx]}
            if not per:
                continue
            lab_mid = next((v.get('label') for v in per.values() if v.get('label')), str(idx))
            L.append(f"### Shown shape {idx}: {short(lab_mid, 90)}")
            L.append("")
            cols = list(per)
            L.append("| # | " + " | ".join(f"{r}: kernel (µs, ×calls, grid, block)" for r in cols) + " |")
            L.append("|" + "---|" * (1 + len(cols)))
            n = max(len(per[c]["kernels"]) for c in cols)
            for i in range(min(n, 14)):
                cells = []
                for c in cols:
                    ks = per[c]["kernels"]
                    if i < len(ks):
                        k = ks[i]
                        cells.append(f"`{short(k['name'], 52)}` {k['us']:.2f} ×{k['calls']} "
                                     f"{k.get('grid') or ''} {k.get('block') or ''}")
                    else:
                        cells.append("")
                L.append(f"| {i + 1} | " + " | ".join(cells) + " |")
            L.append("")
            for c in cols:
                t = per[c]
                rest = t["kernels"][14:]
                if rest:
                    L.append(f"- {c}: {len(rest)} more kernels, {sum(k['us'] for k in rest):.2f} µs, e.g. "
                             + ", ".join(f"`{short(k['name'], 40)}` {k['us']:.2f}" for k in rest[:4]))
            L.append("")

    # ncu
    ncu = doc.get("ncu") or {}
    if ncu:
        L.append("## ncu (top kernels, eager kernel_fn, --clock-control none)")
        L.append("")
        for name, d in sorted(ncu.items()):
            rows = d.get("rows", [])[:3]
            if not rows:
                continue
            L.append(f"**{name}**")
            L.append("")
            L.append("| kernel | time ns | DRAM % | occ % | inst/cyc | regs | smem dyn | grid | stalls (top) |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in rows:
                m = r["metrics"]
                st = ", ".join(f"{s['reason']} {s['val']:.2f}" for s in r.get("stalls", [])[:3])
                L.append(f"| `{short(r['kernel'], 60)}` | {m.get('gpu__time_duration.sum', float('nan')):.0f} | "
                         f"{m.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', float('nan')):.1f} | "
                         f"{m.get('sm__warps_active.avg.pct_of_peak_sustained_active', float('nan')):.1f} | "
                         f"{m.get('sm__inst_issued.avg.per_cycle_active', float('nan')):.2f} | "
                         f"{m.get('launch__registers_per_thread', float('nan')):.0f} | "
                         f"{m.get('launch__shared_mem_per_block_dynamic', float('nan')):.0f} | "
                         f"{m.get('launch__grid_size', float('nan')):.0f} | {st} |")
            L.append("")
    L.append("Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: "
             f"`h200/vjeux_cmp/results/{doc['problem']}.json`.")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", choices=ORDER, default=None)
    ap.add_argument("--quick", action="store_true", help="3 representative shapes, 8 replays, 1 trace")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--flush-mb", type=int, default=DEFAULT_FLUSH_MB)
    ap.add_argument("--files", default=None, help="comma-separated roles (default: all of the problem)")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--ncu", action="store_true", help="after timing+trace run cmp_ncu.sh on the top kernels")
    ap.add_argument("--ncu-parse", action="store_true", help="only fold existing cmp_ncu.sh CSVs into the results")
    ap.add_argument("--ncu-shapes", default=None, help="ncu: shape indices (default: 2 representative)")
    ap.add_argument("--ncu-files", default=None, help="ncu: roles (default: same as --files)")
    ap.add_argument("--ncu-top", type=int, default=3, help="ncu: kernels per file (by traced time)")
    ap.add_argument("--ncu-plan", action="store_true", help="internal: print the ncu plan for cmp_ncu.sh")
    ap.add_argument("--small-weights", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--output", default=str(_DEFAULT_OUT))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--role", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--file", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    global RESULTS
    RESULTS = Path(args.output).resolve()

    if args.quick and args.reps == DEFAULT_REPS:
        args.reps = 8

    if args.list:
        for p in ORDER:
            print(f"{p}:")
            for role, rel in PROBLEMS[p]["files"]:
                f = role_path(rel)
                flags = diag_on(diag_flags(f)) if f.exists() else ["MISSING FILE"]
                print(f"  {role:<12} {rel:<60} {'DIAG ON: ' + str(flags) if flags else 'ok'}")
        return 0

    if args.worker:
        return run_worker(args)

    if not args.problem:
        ap.error("--problem is required (or --list)")

    if args.ncu_parse:
        doc = json.loads((RESULTS / f"{args.problem}.json").read_text())
        doc["ncu"] = parse_ncu(args.problem)
        (RESULTS / f"{args.problem}.json").write_text(json.dumps(doc, indent=1, default=str))
        (RESULTS / f"{args.problem}.md").write_text(md_report(doc))
        print(f"ncu summary folded into {RESULTS / (args.problem + '.json')}")
        return 0

    if args.ncu_plan:
        return ncu_plan(args.problem, args)

    spec = PROBLEMS[args.problem]
    files = spec["files"]
    if args.files:
        want = [x.strip() for x in args.files.split(",") if x.strip()]
        files = [f for f in files if f[0] in want]
        missing = set(want) - {f[0] for f in files}
        if missing:
            ap.error(f"unknown role(s) {sorted(missing)}; have {[f[0] for f in spec['files']]}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"[cmp] {args.problem}: " + ", ".join(r for r, _ in files) + f"  ({args.reps} reps, quick={args.quick})")
    # refuse to time a file whose diagnostic switches are on
    for role, rel in files:
        f = role_path(rel)
        if not f.exists():
            ap.error(f"missing file for {role}: {rel}")
        on = diag_on(diag_flags(f))
        if on:
            ap.error(f"{rel}: diagnostic flags are ON ({on}); turn them off before timing")
    results = []
    for i, (role, rel) in enumerate(files, 1):
        results.append(run_one(args.problem, role, rel, args, i, len(files)))
    doc = merge(args.problem, results, args)
    bad = [f["role"] for f in results if f.get("status") != "ok"]
    print("\n" + "=" * 78)
    for f in results:
        c = doc["compare"]["per_file"].get(f["role"], {})
        print(f"{f['role']:<12} {f.get('status', '?'):<12} prepare {f.get('prepare_s', '-'):>7}s "
              f"geomean {f.get('geomean_us', '-')} us  ratio {c.get('geomean', '-')}  w {c.get('weighted', '-')}")
    if bad:
        print("not ok: " + ", ".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
