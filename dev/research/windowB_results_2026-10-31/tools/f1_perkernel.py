#!/usr/bin/env python3
"""F1 per-kernel split (DESK, from the fetched nsys cuda_gpu_trace CSVs; same replay cut as lab/ablate_compare.py: replays start at each
reduce_kernel (the flush), first 2 replays dropped, trailing memsets dropped). Per kernel POSITION the median duration over the kept replays
(PLAIN node duration, not rule A/B: PDL overlap is not resolved here), kernel role from tt/roles.py. Writes f1_per_kernel.md/.json."""
import csv, json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "dev/research/timing_table"))
from tt import roles                      # noqa: E402
D = ROOT / "h200/results/f1_spans"
TAGS = ["f2_np2c", "f2_np2d", "f2_np2f", "f2_np2cb"]
out, res = {}, []
for tag in TAGS:
    order = json.load(open(D / f"{tag}_nsys.order.json"))
    reps = order["reps"]
    rows = list(csv.DictReader(open(D / f"{tag}_nsys_cuda_gpu_trace.csv")))
    rps, cur = [], None
    for r in rows:
        if "reduce_kernel" in r["Name"]:
            cur = []; rps.append(cur)
        elif cur is not None:
            cur.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]))
    for rp in rps:
        while rp and rp[-1][2].startswith("[CUDA memset]"):
            rp.pop()
    for si, s in enumerate(order["shapes"]):
        rs = rps[si * reps:(si + 1) * reps][2:]
        seqs = {tuple(x[2] for x in r) for r in rs}
        assert len(seqs) == 1, (tag, si, "kernel sequence differs between replays")
        names = [x[2] for x in rs[0]]
        per = []
        for k, nm in enumerate(names):
            d = [r[k][1] / 1e3 for r in rs]
            per.append(dict(pos=k, name=roles.short_name(nm), role=roles.role_of(nm)[0] if isinstance(roles.role_of(nm), tuple) else roles.role_of(nm),
                            dur_med_us=round(statistics.median(d), 3), dur_min_us=round(min(d), 3), dur_max_us=round(max(d), 3)))
        span = [(max(x[0] + x[1] for x in r) - r[0][0]) / 1e3 for r in rs]
        res.append(dict(tag=tag, shape=s["text"], T=s["T"], n_replays=len(rs), span_med_us=round(statistics.median(span), 3), kernels=per))
Path(D.parent.parent.parent / "dev/research/windowB_results_2026-10-31/f1_per_kernel.json").write_text(json.dumps(res, indent=1))
md = ["# F1 per-kernel split (MEASURED, desk, from h200/results/f1_spans/*_cuda_gpu_trace.csv)", "",
      "Plain node duration medians (µs) per kernel position over the kept replays (first 2 of 20 dropped); PDL overlap NOT resolved (not rule A/B); a node trace, not P1. "
      "Span = first kernel start -> last kernel end, as `compare.txt`. np2cb = np2c re-run (noise/drift reference).", ""]
by = {}
for r in res:
    by.setdefault(r["shape"], {})[r["tag"]] = r
for shape, d in by.items():
    md.append(f"## {shape} (T={d['f2_np2c']['T']})")
    md.append("| variant | span | kernels (name [role]: µs) |"); md.append("|---|---|---|")
    for tag in TAGS:
        r = d[tag]
        md.append(f"| {tag[3:]} | {r['span_med_us']:.2f} | " + "; ".join(f"{k['name']} [{k['role']}] {k['dur_med_us']:.2f}" for k in r["kernels"]) + " |")
    md.append("")
(Path(__file__).resolve().parents[1] / "f1_per_kernel.md").write_text("\n".join(md))
print(len(res), "variant-shape entries")
