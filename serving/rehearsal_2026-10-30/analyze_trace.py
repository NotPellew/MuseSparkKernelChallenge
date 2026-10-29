#!/usr/bin/env python3
"""Per-step time split of a torch-profiler trace of the serving loop (SGLang /start_profile, with_stack=True).

  python3 analyze_trace.py <trace.json[.gz]> [--json out.json]

A step = one target verify forward: from one target forward's first GPU kernel to the next one's. In each step:
  moe        routed experts (ours: moe_fused; stock: Marlin GEMMs, moe_align, silu_and_mul, the post-expert finalize)
  attention  FA3 / flash kernels launched by the target
  lm_head    the target's largest GEMM after its last MoE kernel (the head; vocab 202048 here = 8x one rank's shard)
  target_gemm  other target GEMMs (q/kv/o/gate, pre/post_expert_proj, router)
  target_other the rest of the target forward (norms, rope, residual gates, routing top-k, casts)
  drafter    every kernel launched under the DFlash draft model / draft runner (incl. context-KV append)
  select     the DFlash2 candidate selector (kernel name or Python scope: selector / lattice / walk)
  accept     acceptance, sampling, commit, bookkeeping kernels outside the forwards
  memcpy     memcpy / memset on the GPU
  idle       step - union(all GPU activity): the non-forward overhead visible in the trace
Context comes from the Python stack around each launch (cudaLaunchKernel or cudaGraphLaunch); kernel names refine it.
HEURISTIC, not ground truth: the per-bucket top kernels are printed so a reader can audit; "unattributed" is reported.
The profiler's Python tracer slows the host, so `idle` here over-states the unprofiled overhead; the pre-registered
non-forward overhead is (unprofiled step time from result.json) - (GPU busy per step from here), see summarize.py.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import gzip
import json
import re
import statistics
import sys

MOE = re.compile(r"moe_fused|marlin|Marlin|moe_align|silu_and_mul|post_expert|moe_wna16|fused_moe", re.I)
ATTN = re.compile(r"flash|fmha|FlashAttn|mha_|attention|splitkv", re.I)
GEMM = re.compile(r"gemm|nvjet|cutlass|xmma|cublas|matmul|sm90_|Kernel2|wgmma", re.I)
SEL = re.compile(r"selector|walk", re.I)
CTX = [  # first match wins, innermost frames first
    ("select", re.compile(r"selector|lattice|candidate_select", re.I)),
    ("drafter", re.compile(r"models/dflash\.py|draft_model|draft_runner|_draft|append_target_hidden|draft_worker", re.I)),
    ("accept", re.compile(r"_accept|commit|sampl|_greedy|verify_input|bonus", re.I)),
    ("target", re.compile(r"muse_spark|logits_processor|model_runner|cuda_graph_runner|forward_extend|forward_decode|target", re.I)),
]


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        d = json.load(fh)
    return d["traceEvents"] if isinstance(d, dict) else d


def contexts(events):
    """correlation id -> context label, from the Python frames enclosing each launch on its thread."""
    py = collections.defaultdict(list)
    rt = []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat == "python_function":
            py[(e["pid"], e["tid"])].append((e["ts"], e["ts"] + e.get("dur", 0), e["name"]))
        elif cat in ("cuda_runtime", "cuda_driver") and "aunch" in e["name"]:
            corr = e.get("args", {}).get("correlation")
            if corr is not None:
                rt.append((e["pid"], e["tid"], e["ts"], corr, e["name"]))
    for v in py.values():
        v.sort()
    out, graph = {}, set()
    for pid, tid, ts, corr, name in rt:
        if "Graph" in name:
            graph.add(corr)
        frames = py.get((pid, tid), [])
        i = bisect.bisect_right(frames, (ts, float("inf"), ""))
        stack = [f[2] for f in frames[max(0, i - 400):i] if f[0] <= ts <= f[1]]
        label = "other"
        for lab, rx in CTX:
            if any(rx.search(s) for s in reversed(stack)):
                label = lab
                break
        out[corr] = label
    return out, graph


def analyze(path):
    ev = load(path)
    ctx, graph = contexts(ev)
    kern = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
                  key=lambda e: e["ts"])
    if not kern:
        raise SystemExit(f"{path}: no GPU events")
    by_launch = collections.defaultdict(list)
    for e in kern:
        by_launch[e.get("args", {}).get("correlation", -1)].append(e)
    labels = {}
    target_starts = []
    for corr, ks in by_launch.items():
        c = ctx.get(corr, "other")
        has_moe = any(MOE.search(k["name"]) for k in ks if k.get("cat") == "kernel")
        if has_moe:
            c = "target"  # only the target has routed experts
        last_moe = max((i for i, k in enumerate(ks) if MOE.search(k["name"])), default=-1)
        head = None
        if c == "target" and last_moe >= 0:
            tail = [(k["dur"], i) for i, k in enumerate(ks) if i > last_moe and GEMM.search(k["name"])]
            head = max(tail)[1] if tail else None
            target_starts.append(ks[0]["ts"])
        for i, k in enumerate(ks):
            n = k["name"]
            if k.get("cat") != "kernel":
                b = "memcpy"
            elif SEL.search(n) or c == "select":
                b = "select"
            elif c == "drafter":
                b = "drafter"
            elif c == "target":
                b = ("moe" if MOE.search(n) else "lm_head" if i == head else "attention" if ATTN.search(n)
                     else "target_gemm" if GEMM.search(n) else "target_other")
            elif c == "accept":
                b = "accept"
            else:
                b = "unattributed"
            labels[id(k)] = b
    target_starts = sorted(set(target_starts))
    if len(target_starts) < 3:
        raise SystemExit(f"{path}: only {len(target_starts)} target forwards found; cannot segment steps")
    steps = []
    starts = [k["ts"] for k in kern]
    for a, b in zip(target_starts, target_starts[1:]):
        i0, i1 = bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)
        acc = collections.Counter()
        busy, cur_end = 0.0, a
        for k in kern[i0:i1]:
            s, e = k["ts"], min(k["ts"] + k.get("dur", 0), b)
            acc[labels[id(k)]] += e - s
            if e > cur_end:
                busy += e - max(s, cur_end)
                cur_end = e
        acc["idle"] = (b - a) - busy
        steps.append({"step_us": b - a, "busy_us": busy, **acc})
    keys = ["moe", "attention", "lm_head", "target_gemm", "target_other", "drafter", "select", "accept", "memcpy",
            "unattributed", "idle"]
    med_step = statistics.median(s["step_us"] for s in steps)
    summary = {"trace": path, "steps": len(steps), "step_us_median": med_step,
               "busy_us_median": statistics.median(s["busy_us"] for s in steps),
               "graph_launches": len(graph & set(by_launch)), "bucket_us_median": {}, "bucket_share": {}}
    for k in keys:
        v = statistics.median(s.get(k, 0.0) for s in steps)
        summary["bucket_us_median"][k] = v
        summary["bucket_share"][k] = v / med_step
    tot = collections.Counter()
    bk = {}
    for k in kern:
        tot[k["name"]] += k.get("dur", 0)
        bk[k["name"]] = labels[id(k)]
    window = target_starts[-1] - target_starts[0]
    summary["top_kernels"] = [{"name": n[:140], "bucket": bk[n], "us_per_step": t / max(1, len(steps)),
                               "share_of_window": t / window} for n, t in tot.most_common(30)]
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--json")
    a = ap.parse_args()
    s = analyze(a.trace)
    print(f"{s['trace']}: {s['steps']} steps, step {s['step_us_median'] / 1e3:.2f} ms, GPU busy {s['busy_us_median'] / 1e3:.2f} ms")
    for k, v in s["bucket_us_median"].items():
        print(f"  {k:13s} {v / 1e3:8.3f} ms  {100 * s['bucket_share'][k]:5.1f} %")
    print("  top kernels:")
    for t in s["top_kernels"][:20]:
        print(f"    {t['us_per_step']:9.1f} us/step  {t['bucket']:12s} {t['name'][:100]}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(s, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
