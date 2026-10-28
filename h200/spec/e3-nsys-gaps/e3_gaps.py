#!/usr/bin/env python3
"""E3 - nsys timeline of a replayed decode-layer graph: per-kernel durations and inter-kernel gaps.

Hypothesis
  Under CUDA-graph replay the GPU still pays a gap between consecutive kernels (node dispatch /
  dependency resolution). If the gaps add up to more than ~2 us per call, graph-level PDL or fusing
  the pair on either side of the biggest gap is worth building; if they are a few hundred ns, the
  node count itself (13 vs vjeux's 9) is the only structural lever.

Measured
  For each file (our board row and vjeux's decode layer) `h200/nsys.sh` profiles `--iters 3` graph
  replays of ONE scored shape with `--cuda-graph-trace=node` (per-node start/end, not one blob), then
  this script reads `<name>_cuda_gpu_trace.csv` and, per replay, reports:
    span (first kernel start -> last kernel end), busy (sum of kernel durations), idle (span - busy),
    every gap between consecutive kernels (prev name -> next name, us; negative = overlap/PDL),
    the per-kernel median duration table, and the gap budget (sum of gaps as % of span).
  Both files are measured on the same node, in the same session, so the comparison is paired.

Decision this informs
  * gaps >= 2 us aggregate, or one gap > 1 us that sits before a fusable kernel -> E3 (graph-level
    PDL) / E9 (fuse the pair) get a target, and vjeux's 9-vs-13 node gap is explained by dispatch;
  * gaps a few hundred ns -> node dispatch is not the lever; kernel efficiency is (E16/E17).
  nsys is NOT in every image: if it is missing this job prints SKIP and exits 0 in under a minute
  (a CUPTI/torch.profiler fallback is deliberately not used - its per-node overhead corrupts exactly
  the inter-kernel gap signal this experiment exists to measure).

usage: python3 h200/spec/e3-nsys-gaps/e3_gaps.py [--indices 2] [--iters 3] [--out DIR] [--max-s 780]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

H200 = Path(__file__).resolve().parents[2]
REPO = H200.parent
sys.path.insert(0, str(H200))

ROLES = (("ours", "problems/decode_layer/cand_o11a_cz_frozen.py"),
         ("vjeux", "h200/vjeux_cmp/vjeux/muse_decode_layer.py"))


def find_nsys() -> str | None:
    cand = []
    if os.environ.get("OKC_NSYS"):
        cand.append(os.environ["OKC_NSYS"])
    cand += [shutil.which("nsys") or ""] + [str(p) for p in sorted(Path("/usr/local").glob("cuda*/bin/nsys"))] \
        + [str(p) for p in sorted(Path("/opt/nvidia/nsight-systems").glob("*/bin/nsys"))]
    for c in cand:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


# --------------------------------------------------------------------------------------------- csv
def _f(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def read_trace(path: Path) -> list[dict]:
    import csv
    rows = list(csv.DictReader(path.read_text(errors="replace").splitlines()))
    if not rows:
        return []
    keys = list(rows[0])
    sk = next((k for k in keys if k.startswith("Start")), None)
    dk = next((k for k in keys if k.startswith("Duration")), None)
    nk = "Name" if "Name" in keys else keys[-1]
    gk = next((k for k in ("GrdX", "Grid X", "GridX") if k in keys), None)
    bk = next((k for k in ("BlkX", "Block X", "BlockX") if k in keys), None)
    out = []
    for r in rows:
        s, d = _f(r.get(sk)), _f(r.get(dk))
        if s is None or d is None:
            continue
        out.append({"start": s, "dur": d, "name": r.get(nk) or "?",
                    "grid": r.get(gk) if gk else None, "block": r.get(bk) if bk else None})
    out.sort(key=lambda e: e["start"])
    return out


def split_replays(events: list[dict]) -> list[list[dict]]:
    """The harness reads a 256 MB flush kernel before every timed replay: it is the separator."""
    groups, cur = [], []
    for e in events:
        if "_replica_flush" in e["name"]:
            if cur:
                groups.append(cur)
            cur = []
            continue
        cur.append(e)
    if cur:
        groups.append(cur)
    return groups


def analyse(events: list[dict]) -> dict:
    g = split_replays(events)
    per = []
    for rep in g:
        if not rep:
            continue
        span = max(e["start"] + e["dur"] for e in rep) - min(e["start"] for e in rep)
        busy = sum(e["dur"] for e in rep)
        gaps = []
        for a, b in zip(rep, rep[1:]):
            gaps.append({"us": (b["start"] - (a["start"] + a["dur"])) / 1e3,
                         "prev": a["name"], "next": b["name"]})
        per.append({"span_us": span / 1e3, "busy_us": busy / 1e3, "idle_us": (span - busy) / 1e3,
                    "n_kernels": len(rep), "gaps": gaps,
                    "kernels": [{"name": e["name"], "us": e["dur"] / 1e3, "grid": e["grid"],
                                 "block": e["block"]} for e in rep]})
    if not per:
        return {"status": "no_replays"}
    med = lambda xs: round(statistics.median(xs), 3)  # noqa: E731
    base = max(per, key=lambda r: r["n_kernels"])  # the replay with the full node list
    kernels = []
    for i, k in enumerate(base["kernels"]):
        dur = [r["kernels"][i]["us"] for r in per if len(r["kernels"]) == len(base["kernels"])]
        kernels.append({"name": k["name"], "us": round(med(dur), 3), "grid": k["grid"], "block": k["block"],
                        "share_pct": round(100 * med(dur) / med([r["busy_us"] for r in per]), 1)})
    kernels.sort(key=lambda k: -k["us"])
    gaps = []
    for i in range(len(base["gaps"])):
        same = [r["gaps"][i] for r in per if len(r["gaps"]) > i and r["gaps"][i]["next"] == base["gaps"][i]["next"]]
        if not same:
            continue
        gaps.append({"prev": base["gaps"][i]["prev"], "next": base["gaps"][i]["next"],
                     "us": round(med([x["us"] for x in same]), 3),
                     "max_us": round(max(x["us"] for x in same), 3)})
    pos = [x["us"] for x in gaps if x["us"] > 0]
    neg = [x["us"] for x in gaps if x["us"] < 0]
    return {"status": "ok", "replays": len(per),
            "span_us": med([r["span_us"] for r in per]),
            "busy_us": med([r["busy_us"] for r in per]),
            "idle_us": med([r["idle_us"] for r in per]),
            "overlap_us": round(-sum(neg), 3),
            "n_kernels": base["n_kernels"],
            "gap_sum_us": round(sum(x["us"] for x in gaps), 3),
            "gap_pos_sum_us": round(sum(pos), 3),
            "gap_frac_pct": round(100 * sum(x["us"] for x in gaps) / med([r["span_us"] for r in per]), 2),
            "gaps_over_0p5us": sum(1 for x in gaps if x["us"] > 0.5),
            "gaps_over_1us": sum(1 for x in gaps if x["us"] > 1.0),
            "overlaps": [x for x in gaps if x["us"] < -0.05],
            "kernels": kernels, "gaps": gaps}


# --------------------------------------------------------------------------------------------- driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indices", default="2", help="comma-separated scored shape indices (default 2 = batch 16 sliding)")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--roles", default="ours,vjeux", help="comma-separated subset (smoke tests)")
    ap.add_argument("--max-s", type=float, default=780.0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent.parent / "results/spec/e3-nsys-gaps"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"nsys": find_nsys(), "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "iters": args.iters,
           "indices": [int(i) for i in args.indices.split(",") if i.strip()], "results": {}}
    jp = out / "e3_gaps.json"

    if not doc["nsys"]:
        doc["status"] = "skipped"
        doc["why"] = "nsys not found in the image; a CUPTI fallback would corrupt the gap signal"
        jp.write_text(json.dumps(doc, indent=1))
        print("[e3] SKIP: nsys not found in this image (torch.profiler fallback not used on purpose)")
        print(f"[e3] wrote {jp}")
        return 0
    print(f"[e3] nsys: {doc['nsys']}", flush=True)

    want = {r.strip() for r in args.roles.split(",") if r.strip()}
    t0 = time.time()
    for idx in doc["indices"]:
        for role, rel in ROLES:
            if role not in want:
                continue
            name = f"{role}_s{idx}"
            rem = args.max_s - (time.time() - t0)
            if rem < 240:
                doc["results"].setdefault(name, {"status": "skipped", "why": f"budget: {rem:.0f}s left"})
                print(f"[e3] skip {name}: {rem:.0f}s left of the budget", flush=True)
                continue
            log = out / f"{name}.nsys.sh.log"
            cmd = ["bash", "h200/nsys.sh", "--cand", rel, "--problem", "decode", "--index", str(idx),
                   "--iters", str(args.iters), "--mode", "graph", "--out", str(out), "--name", name]
            print(f"[e3] ======== {name}: {' '.join(cmd)}", flush=True)
            with open(log, "w") as fh:
                rc = subprocess.call(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, OKC_NSYS=doc["nsys"]))
            trace = out / f"{name}_cuda_gpu_trace.csv"
            entry = {"role": role, "file": rel, "index": idx, "nsys_rc": rc, "log": str(log),
                     "trace": str(trace) if trace.exists() else None}
            if not trace.exists():
                entry["status"] = "no_trace"
                print(f"[e3] {name}: no trace (rc={rc}), see {log}", flush=True)
            else:
                try:
                    entry.update(analyse(read_trace(trace)))
                except Exception as e:  # noqa: BLE001
                    entry.update(status="parse_failed", error=f"{type(e).__name__}: {e}")
                if entry.get("status") == "ok":
                    print(f"[e3] {name}: {entry['n_kernels']} kernels, span {entry['span_us']:.2f} us, "
                          f"busy {entry['busy_us']:.2f}, span-busy {entry['idle_us']:.2f} "
                          f"(overlap {entry['overlap_us']:.2f}), "
                          f"chain gaps {entry['gap_sum_us']:+.2f} us ({entry['gap_frac_pct']:+.2f}% of span), "
                          f"{entry['gaps_over_0p5us']} gaps > 0.5 us, {entry['gaps_over_1us']} > 1 us", flush=True)
                    for k in entry["kernels"][:6]:
                        print(f"[e3]     {k['us']:8.2f} us {k['share_pct']:5.1f}%  grid {k['grid']}  {k['name'][:88]}")
                    for gp in sorted(entry["gaps"], key=lambda x: -x["us"])[:5]:
                        print(f"[e3]     gap {gp['us']:7.2f} us  {gp['prev'][:44]} -> {gp['next'][:44]}")
            doc["results"][name] = entry
            jp.write_text(json.dumps(doc, indent=1, default=str))

    # paired comparison
    print("\n[e3] paired table (same node, same session):")
    for idx in doc["indices"]:
        a, b = doc["results"].get(f"ours_s{idx}", {}), doc["results"].get(f"vjeux_s{idx}", {})
        if a.get("status") == "ok" and b.get("status") == "ok":
            print(f"[e3] shape {idx}: ours {a['n_kernels']} kernels span {a['span_us']:.2f} us "
                  f"(busy {a['busy_us']:.2f}, chain gaps {a['gap_sum_us']:+.2f})  |  "
                  f"vjeux {b['n_kernels']} kernels span {b['span_us']:.2f} us "
                  f"(busy {b['busy_us']:.2f}, chain gaps {b['gap_sum_us']:+.2f})")
            print(f"[e3] shape {idx}: chain gaps are {a['gap_frac_pct']:+.2f}% of our span and "
                  f"{b['gap_frac_pct']:+.2f}% of vjeux's; gap sum difference "
                  f"{a['gap_sum_us'] - b['gap_sum_us']:+.2f} us per call; positive gaps only: "
                  f"ours {a['gap_pos_sum_us']:.2f} us, vjeux {b['gap_pos_sum_us']:.2f} us")
        else:
            print(f"[e3] shape {idx}: incomplete (ours={a.get('status')}, vjeux={b.get('status')})")
    doc["wall_s"] = round(time.time() - t0, 1)
    jp.write_text(json.dumps(doc, indent=1, default=str))
    print(f"\n[e3] wrote {jp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
