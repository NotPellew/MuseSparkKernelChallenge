#!/usr/bin/env python3
"""Per-stage attribution of two okc judge profiles (hard2b board run vs keell pf check). MEASURED inputs only:
the judge's per-kernel GPU-time rows (top 12 per shape; the rest is reported as 'unlisted' = total - listed).

    python3 problems/prefill_layer/finalpush_20261102/attribution.py

GPU time of a kernel that overlaps another (PDL, side stream) includes its wait, so stage sums can exceed the
replay time; 'busy' is the judge's own overlap-corrected GPU-busy figure when it printed one.
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = {
    "hard2b": "problems/prefill_layer/rebase/profiles/cand_vj_hard2b.7ea4a2e9681a419c.json",
    "keell_pf": "problems/prefill_layer/pubbase_20261102/keell/profiles/cand_keell_pf.0c79d0f404f24842.json",
}
STAGES = ["attention", "qk_prep", "dense_gemm", "router", "moe_experts", "moe_glue", "boundaries", "other", "unlisted"]


def stage(name):
    n = name
    if "okc_attn::" in n or "flash::" in n or "FlashAttn" in n or "norm_gate" in n:
        return "attention"
    if "qk_prep" in n:
        return "qk_prep"
    if "nvjet_sm90_tss" in n or "splitKreduce" in n or "moe_route" in n or "route_kernel" in n:
        return "router"  # FP32-output hi|lo router GEMM, its split-K reduce, the top-8 kernel
    if "nvjet" in n or "cublasLt" in n or "gemm" in n.lower() and "moe" not in n:
        return "dense_gemm"
    if "moe_fused_persistent" in n or "moe_gemm" in n:
        return "moe_experts"
    if "moe_gather" in n or "_combine_kernel" in n or "moe_combine" in n or "moe_plan" in n:
        return "moe_glue"
    if "boundary" in n:
        return "boundaries"
    return "other"


ROW = re.compile(r"^(?P<name>.+?)\s+(?P<us>[0-9.]+) µs\s+(?P<share>[0-9.]+)%\s+(?P<calls>\d+)\s*$")


def parse(report):
    rows, total, busy = [], None, None
    for line in report.splitlines():
        if line.startswith("total"):
            total = float(line.split()[1])
        elif line.startswith("GPU busy"):
            busy = float(re.findall(r"([0-9.]+) µs", line)[0])
        else:
            m = ROW.match(line)
            if m and not line.startswith("kernel"):
                rows.append((m["name"].strip(), float(m["us"]), int(m["calls"])))
    return rows, total, busy


def main():
    data = {}
    for run, path in RUNS.items():
        js = json.load(open(os.path.join(ROOT, path)))
        bench = {}
        for b in js["benchmarks"] if isinstance(js["benchmarks"], list) else []:
            bench[json.dumps(b.get("case", {}), sort_keys=True)] = b
        out = []
        for p in js["profiles"]:
            rows, total, busy = parse(p["report"])
            st = {s: 0.0 for s in STAGES}
            for name, us, _ in rows:
                st[stage(name)] += us
            st["unlisted"] = round(total - sum(us for _, us, _ in rows), 1)
            out.append(dict(case=p["case"], total=total, busy=busy, stages={k: round(v, 1) for k, v in st.items()},
                            rows=rows))
        data[run] = dict(path=path, summary=js.get("summary"), profiles=out, benchmarks=js.get("benchmarks"))
    json.dump(data, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "attribution.json"), "w"), indent=1)
    # markdown table: per shape, stage, hard2b, keell, delta
    lines = []
    for i, (a, b) in enumerate(zip(data["hard2b"]["profiles"], data["keell_pf"]["profiles"])):
        c = a["case"]
        assert c["batch"] == b["case"]["batch"] and c["ctx"] == b["case"]["ctx"] and c["q_len"] == b["case"]["q_len"]
        lines.append(f"\nprofile {i}: B{c['batch']} ctx{c['ctx']} {c['layer']} q{c['q_len']} (weight {c['weight']})")
        lines.append("| stage | hard2b µs | keell pf µs | keell − hard2b |")
        lines.append("|---|---:|---:|---:|")
        for s in STAGES:
            x, y = a["stages"][s], b["stages"][s]
            lines.append(f"| {s} | {x:.1f} | {y:.1f} | {y - x:+.1f} |")
        lines.append(f"| total (sum of GPU time) | {a['total']:.1f} | {b['total']:.1f} | {b['total'] - a['total']:+.1f} |")
        lines.append(f"| GPU busy (overlap-corrected) | {a['busy'] or a['total']:.1f} | {b['busy'] or b['total']:.1f} | "
                     f"{(b['busy'] or b['total']) - (a['busy'] or a['total']):+.1f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
