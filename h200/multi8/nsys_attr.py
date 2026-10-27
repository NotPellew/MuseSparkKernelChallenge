#!/usr/bin/env python3
"""Turn an nsys_step.sh session into the attribution table that decides what to patch next.

    python3 h200/multi8/nsys_attr.py --dir results/<stamp>_nsys-stock
    python3 h200/multi8/nsys_attr.py --dir DIR --concurrency 32 --json
    python3 h200/multi8/nsys_attr.py --selftest

Reads, per concurrency c (subdir c<N>/):
  c<N>_cuda_gpu_kern_sum.csv   kernel totals (nsys stats cuda_gpu_kern_sum)
  c<N>_cuda_gpu_trace.csv      every kernel/memcpy with device + start/duration (for GPU-idle)
  c<N>_nvtx_pushpop_sum.csv    NVTX range totals (scheduler.* stages; SGLANG_ENABLE_NVTX_SCHEDULER=1)
  torchprof/*.trace.json.gz    torch profiler chrome traces (one per rank): step[VERIFY]/step[DRAFT] spans

What it reports:
  * GPU busy vs idle per device (median across the 8 ranks) - how much of a served step is actually compute.
  * kernel buckets by name (moe / attention / norm / gemm / sampling / memcpy / unclassified) with their share of
    GPU time, and the top kernels by total time, so the table can be refined from data rather than guesses.
  * scheduler stage shares from the scheduler.* NVTX ranges (recv_requests, get_next_batch_to_run, run_batch,
    process_batch_result, ...), divided by the number of ranks and by the capture wall time.
  * the verify/draft split from the torch spans: GPU time under step[VERIFY ...] vs step[DRAFT ...] vs everything
    else. Kernel names cannot separate the two (the drafter and the target run the same kernel families), which is
    why this window exists.

The bucket table is a heuristic on kernel names; --buckets FILE overrides it with [[name, regex], ...].
"""
from __future__ import annotations

import argparse
import bisect
import csv
import glob
import gzip
import json
import os
import re
import statistics
import sys

DEFAULT_BUCKETS = [
    ["attention", r"flash|fa3|flashatt|paged_att|attention|attn"],
    ["norm", r"rms_?norm|layer_?norm|fused_add_rms"],
    ["moe", r"marlin|moe|expert|grouped_gemm|topk_softmax|silu_and_mul"],
    ["gemm", r"gemm|cutlass|nvjet|cublas|wgrad|dgrad|linear"],
    ["sampling", r"sampling|chain_spec|top_k_top_p|argmax|penalt|logprob|accept"],
    ["memcpy", r"memcpy|memset|Memcpy|Memset"],
]

BUCKETS = DEFAULT_BUCKETS

SPAN_LABELS = [
    ("verify", r"^step\[VERIFY|step\[TARGET_VERIFY"),
    ("draft", r"^step\[DRAFT|spec.*draft|\bdraft\b"),
    ("prefill", r"^step\[(EXTEND|PREFILL|MIXED)"),
    ("decode", r"^step\[DECODE"),
]


def human_ns(ns: float) -> str:
    if ns >= 1e9:
        return f"{ns / 1e9:.2f}s"
    if ns >= 1e6:
        return f"{ns / 1e6:.1f}ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.1f}us"
    return f"{ns:.0f}ns"


def read_csv(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


def col(row: dict, *names, default=""):
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return default


def find_file(d: str, pattern: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(d, pattern)))
    return hits[-1] if hits else None


def bucket_of(name: str, buckets: list[list[str]]) -> str:
    for label, pat in buckets:
        if re.search(pat, name, re.IGNORECASE):
            return label
    return "unclassified"


def nsys_kernels(d: str) -> dict:
    """Bucket the kernel summary; also derive per-device busy/idle from the trace."""
    out = {"available": False, "buckets": {}, "top": [], "total_ns": 0.0, "idle_median": None, "devices": []}
    ksum = find_file(d, "*cuda_gpu_kern_sum.csv")
    if ksum:
        rows = read_csv(ksum)
        total = 0.0
        buckets: dict[str, float] = {}
        top = []
        for r in rows:
            name = col(r, "Name")
            try:
                t = float(col(r, "Total Time (ns)", default="0"))
            except ValueError:
                continue
            if not name or t <= 0:
                continue
            total += t
            buckets[bucket_of(name, BUCKETS)] = buckets.get(bucket_of(name, BUCKETS), 0.0) + t
            top.append((t, name))
        out.update(available=True, buckets=buckets, total_ns=total,
                   top=[{"name": n, "ns": t, "share": (t / total if total else 0)} for t, n in
                        sorted(top, reverse=True)[:12]])
        out["shares"] = {k: (v / total if total else 0) for k, v in sorted(buckets.items(), key=lambda kv: -kv[1])}
    trace = find_file(d, "*cuda_gpu_trace.csv")
    if trace:
        rows = read_csv(trace)
        per_dev: dict[str, list[tuple[float, float]]] = {}
        for r in rows:
            dev = col(r, "Device", default="?")
            name = col(r, "Name")
            if not name or "memcpy" in name.lower() or "memset" in name.lower() or name.startswith("["):
                pass  # memcpys still occupy the GPU: keep them
            try:
                start = float(col(r, "Start (ns)", default="0"))
                dur = float(col(r, "Duration (ns)", default="0"))
            except ValueError:
                continue
            if dur <= 0:
                continue
            per_dev.setdefault(dev, []).append((start, start + dur))
        idles, devs = [], []
        for dev, iv in sorted(per_dev.items()):
            iv.sort()
            merged = []
            for a, b in iv:
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            busy = sum(b - a for a, b in merged)
            wall = (max(b for _, b in merged) - min(a for a, _ in merged)) if merged else 0
            idle = 1 - busy / wall if wall else None
            devs.append({"device": dev, "wall_s": wall / 1e9, "busy_s": busy / 1e9, "idle": idle})
            if idle is not None:
                idles.append(idle)
        out["devices"] = devs
        out["idle_median"] = statistics.median(idles) if idles else None
    return out


def nsys_nvtx(d: str) -> dict:
    out = {"available": False, "ranges": {}, "total_ns": 0.0, "wall_ns": 0.0}
    f = find_file(d, "*nvtx_pushpop_sum.csv") or find_file(d, "*nvtx_sum.csv")
    if not f:
        return out
    rows = read_csv(f)
    total = 0.0
    for r in rows:
        name = col(r, "Range", "Range Name", "Name")
        try:
            t = float(col(r, "Total Time (ns)", "Duration (ns)", default="0"))
        except ValueError:
            continue
        if not name or t <= 0:
            continue
        out["ranges"][name] = out["ranges"].get(name, 0.0) + t
        total += t
    out["available"] = bool(out["ranges"])
    out["total_ns"] = total
    return out


def label_of_span(name: str) -> str | None:
    for label, pat in SPAN_LABELS:
        if re.search(pat, name):
            return label
    return None


def torch_trace(path: str) -> dict:
    """GPU time per step[...] span, via launch correlation -> enclosing user_annotation on the same thread."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    ev = data.get("traceEvents", [])
    gpu_ann = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("ph") == "X"]
    out = {"file": os.path.basename(path), "labels": {}, "gpu_annotation_direct": bool(gpu_ann),
           "kernels": 0, "attributed": 0, "total_ns": 0.0}
    if gpu_ann:
        # easiest and most accurate: device-side user annotations, already scoped by the runtime
        for e in gpu_ann:
            lab = label_of_span(e.get("name", "")) or "other"
            out["labels"][lab] = out["labels"].get(lab, 0.0) + float(e.get("dur", 0) or 0)
            out["total_ns"] += float(e.get("dur", 0) or 0)
            out["attributed"] += 1
        return out

    # fallback: kernels -> correlation -> CPU launch op -> innermost enclosing span
    spans_by_tid: dict[int, list[tuple[float, float, str]]] = {}
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in ("user_annotation", "cpu_op", "python_function"):
            continue
        if e.get("cat") != "user_annotation":
            continue
        name = e.get("name", "")
        if not (name.startswith("step[") or "draft" in name.lower() or "verify" in name.lower()):
            continue
        tid = int(e.get("tid", 0))
        ts = float(e.get("ts", 0))
        spans_by_tid.setdefault(tid, []).append((ts, ts + float(e.get("dur", 0) or 0), name))
    span_starts: dict[int, list[float]] = {}
    for tid in spans_by_tid:
        spans_by_tid[tid].sort()
        span_starts[tid] = [s[0] for s in spans_by_tid[tid]]

    corr: dict[str, tuple[float, int]] = {}
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in ("cpu_op", "user_annotation", "cuda_runtime", "runtime"):
            continue
        ext = (e.get("args") or {}).get("External id")
        if ext is None:
            continue
        corr[str(ext)] = (float(e.get("ts", 0)), int(e.get("tid", 0)))

    total = 0.0
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") != "kernel":
            continue
        dur = float(e.get("dur", 0) or 0)
        if dur <= 0:
            continue
        total += dur
        out["kernels"] += 1
        cid = (e.get("args") or {}).get("correlation")
        hit = corr.get(str(cid)) if cid is not None else None
        lab = None
        if hit is not None:
            ts, tid = hit
            spans = spans_by_tid.get(tid, [])
            if spans:
                i = bisect.bisect_right(span_starts[tid], ts) - 1
                best = None
                while i >= 0:
                    s0, s1, name = spans[i]
                    if s1 >= ts:
                        lab2 = label_of_span(name)
                        if lab2:
                            best = lab2
                            break
                    i -= 1
                lab = best
        if lab:
            out["labels"][lab] = out["labels"].get(lab, 0.0) + dur
            out["attributed"] += 1
    out["total_ns"] = total
    return out


def torch_dir(d: str) -> dict:
    files = sorted(glob.glob(os.path.join(d, "torchprof", "*.trace.json.gz")) +
                   glob.glob(os.path.join(d, "torchprof", "*.trace.json")))
    out = {"files": [], "labels": {}, "total_ns": 0.0, "attributed_ns": 0.0, "kernels": 0, "attributed": 0}
    for f in files:
        try:
            r = torch_trace(f)
        except Exception as e:  # noqa: BLE001 - a broken trace must not kill the report
            out["files"].append({"file": os.path.basename(f), "error": str(e)[:200]})
            continue
        out["files"].append({"file": r["file"], "gpu_annotation_direct": r["gpu_annotation_direct"],
                             "kernels": r["kernels"], "attributed": r["attributed"], "total_ns": r["total_ns"]})
        for k, v in r["labels"].items():
            out["labels"][k] = out["labels"].get(k, 0.0) + v
        out["total_ns"] += r["total_ns"]
        out["kernels"] += r["kernels"]
        out["attributed"] += r["attributed"]
        out["attributed_ns"] += sum(r["labels"].values())
    return out


def analyse_one(d: str) -> dict:
    k = nsys_kernels(d)
    n = nsys_nvtx(d)
    t = torch_dir(d)
    wall_ns = 0.0
    tr = find_file(d, "*cuda_gpu_trace.csv")
    if tr:
        starts, ends = [], []
        for r in read_csv(tr):
            try:
                a = float(col(r, "Start (ns)", default="0"))
                dur = float(col(r, "Duration (ns)", default="0"))
            except ValueError:
                continue
            if dur > 0:
                starts.append(a)
                ends.append(a + dur)
        if starts:
            wall_ns = max(ends) - min(starts)
    nranks = max(1, len(k.get("devices", [])))
    sched = {name: v for name, v in n["ranges"].items() if name.startswith("scheduler.")}
    sched_total = sum(sched.values())
    return {
        "dir": d,
        "wall_s": wall_ns / 1e9,
        "gpu_busy_s": k.get("total_ns", 0.0) / 1e9,
        "gpu_idle_median": k.get("idle_median"),
        "devices": k.get("devices", []),
        "kernel_buckets": k.get("shares", {}),
        "kernel_top": k.get("top", []),
        "kernel_total_ns": k.get("total_ns", 0.0),
        "scheduler_ranges": {name: v / 1e9 for name, v in sorted(sched.items(), key=lambda kv: -kv[1])},
        "scheduler_share": (sched_total / nranks / wall_ns) if wall_ns else None,
        "torch": {
            "span_shares": ({lab: (v / t["total_ns"]) for lab, v in sorted(t["labels"].items(), key=lambda kv: -kv[1])}
                            if t["total_ns"] else {}),
            "span_ns": t["labels"],
            "total_ns": t["total_ns"],
            "coverage": (t["attributed"] / t["kernels"]) if t["kernels"] else None,
            "files": t["files"],
        },
    }


def print_one(c: int, r: dict) -> None:
    extra = f"  GPU idle (median) {100 * r['gpu_idle_median']:.1f}%" if r["gpu_idle_median"] is not None else ""
    print(f"\n=== c={c}  wall {r['wall_s']:.2f}s  kernels {human_ns(r['kernel_total_ns'])}{extra}")
    if r["devices"]:
        d0 = r["devices"][0]
        print(f"    {len(r['devices'])} device(s), e.g. {d0['device']}: busy {d0['busy_s']:.2f}s of {d0['wall_s']:.2f}s")
    if r["kernel_buckets"]:
        print("    kernel time by bucket: " + "  ".join(f"{k} {100 * v:.0f}%" for k, v in r["kernel_buckets"].items()))
    if r["scheduler_ranges"]:
        print(f"    scheduler NVTX (share of wall, {r['scheduler_share']:.0%} total):")
        for name, s in list(r["scheduler_ranges"].items())[:8]:
            print(f"      {name:<38s} {s:7.3f}s")
    t = r["torch"]
    if t["span_shares"]:
        print("    torch spans, share of profiled GPU time: "
              + "  ".join(f"{k} {100 * v:.0f}%" for k, v in t["span_shares"].items()))
        if t["coverage"] is not None:
            print(f"      kernels matched to a span: {100 * t['coverage']:.0f}% ({len(t['files'])} trace file(s))")
    else:
        print("    torch spans: none (no --torch-profile, or the traces were not written)")
    if r["kernel_top"]:
        print("    top kernels:")
        for k in r["kernel_top"][:6]:
            print(f"      {100 * k['share']:5.1f}%  {human_ns(k['ns']):>8s}  {k['name'][:70]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="", help="an nsys_step.sh session dir (contains c16/, c32/, ...)")
    ap.add_argument("--concurrency", default="", help="only this rung (default: every c<N>/ found)")
    ap.add_argument("--buckets", default="", help="JSON [[name, regex], ...] to override the kernel buckets")
    ap.add_argument("--out", default="", help="write attribution.json here (default: <dir>/attribution.json)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    global BUCKETS
    if args.buckets:
        BUCKETS = [[str(a), str(b)] for a, b in json.load(open(args.buckets))]
    if args.selftest:
        return selftest()
    if not args.dir:
        ap.error("--dir is required (or --selftest)")
    subs = sorted(glob.glob(os.path.join(args.dir, "c*")))
    subs = [s for s in subs if os.path.isdir(s) and re.fullmatch(r"c\d+", os.path.basename(s))]
    if args.concurrency:
        want = {f"c{x.strip()}" for x in args.concurrency.split(",")}
        subs = [s for s in subs if os.path.basename(s) in want]
    if not subs:
        sys.exit(f"nsys_attr: no c<N>/ subdirectories in {args.dir}")
    results = {}
    for s in subs:
        c = int(os.path.basename(s)[1:])
        r = analyse_one(s)
        results[str(c)] = r
        if not args.json:
            print_one(c, r)
    out = {"session": args.dir, "rungs": results}
    path = args.out or os.path.join(args.dir, "attribution.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"\nwrote {path}")
    return 0


def selftest() -> int:
    import tempfile
    d = tempfile.mkdtemp(prefix="m8_attr_")
    os.makedirs(os.path.join(d, "c16"))
    sub = os.path.join(d, "c16")
    with open(os.path.join(sub, "c16_cuda_gpu_kern_sum.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)",
                    "StdDev (ns)", "Name"])
        w.writerow(["60", "600000", "10", "60000", "1", "1", "1", "0", "fused_marlin_moe_kernel"])
        w.writerow(["30", "300000", "10", "30000", "1", "1", "1", "0", "flash_attn_fwd"])
        w.writerow(["10", "100000", "10", "10000", "1", "1", "1", "0", "chain_speculative_sampling"])
    with open(os.path.join(sub, "c16_cuda_gpu_trace.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Start (ns)", "Duration (ns)", "CorrId", "Device", "Name"])
        for i, name in enumerate(["fused_marlin_moe_kernel", "flash_attn_fwd", "chain_speculative_sampling"]):
            w.writerow([i * 1_000_000, 800_000, i, "NVIDIA H200 (0)", name])
    with open(os.path.join(sub, "c16_nvtx_pushpop_sum.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)",
                    "StdDev (ns)", "Range"])
        w.writerow(["50", "2400000", "8", "300000", "1", "1", "1", "0", "scheduler.run_batch"])
        w.writerow(["20", "960000", "8", "120000", "1", "1", "1", "0", "scheduler.get_next_batch_to_run"])
    k = nsys_kernels(sub)
    assert abs(k["shares"]["moe"] - 0.6) < 1e-6, k["shares"]
    assert abs(k["shares"]["attention"] - 0.3) < 1e-6
    assert abs(k["shares"]["sampling"] - 0.1) < 1e-6
    # 2.4 ms busy over a 2.8 ms span -> 14.3% idle
    assert k["idle_median"] is not None and abs(k["idle_median"] - 0.1429) < 0.01, k["idle_median"]
    n = nsys_nvtx(sub)
    assert n["ranges"]["scheduler.run_batch"] == 2_400_000, n
    # synthetic torch trace: one kernel whose correlation points into a step[VERIFY] span
    trace = {"traceEvents": [
        {"ph": "X", "cat": "user_annotation", "name": "step[VERIFY bs=16]", "tid": 7, "ts": 1000.0, "dur": 5000.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "tid": 7, "ts": 2000.0, "dur": 100.0,
         "args": {"External id": 42}},
        {"ph": "X", "cat": "kernel", "name": "fused_marlin_moe_kernel", "tid": 7, "ts": 2500.0, "dur": 900.0,
         "args": {"correlation": 42, "device": 0}},
        {"ph": "X", "cat": "kernel", "name": "orphan_kernel", "tid": 7, "ts": 2600.0, "dur": 100.0,
         "args": {"correlation": 99, "device": 0}},
    ]}
    tp = os.path.join(sub, "torchprof")
    os.makedirs(tp)
    with open(os.path.join(tp, "c16-TP-0.trace.json"), "w") as fh:
        json.dump(trace, fh)
    t = torch_dir(sub)
    assert abs(t["labels"]["verify"] - 900.0) < 1e-6, t
    assert t["kernels"] == 2 and t["attributed"] == 1, t
    r = analyse_one(sub)
    assert abs(r["kernel_buckets"]["moe"] - 0.6) < 1e-6
    print("selftest: OK (kernel buckets, GPU idle, NVTX scheduler, torch span attribution)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
