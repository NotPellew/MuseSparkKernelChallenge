"""O3b -- DRAM bytes and achieved bandwidth per decode kernel, on the graph-replayed layer.

DEV_SESSION O3b: "DRAM bytes + achieved bandwidth per decode kernel (ncu dram__bytes_read.sum,
gpu__time_duration.sum per kernel on the graph-replayed layer, T1 sliding/full + T16/T32) ... DeepSeek
decode ideas: projections may stream at only 1.5-3.1 TB/s vs MoE 4.6 TB/s -- this decides whether the
decode round is a projection-bandwidth round or a fusion round."

One process for every shape (prepare is ~170-210 s). Each shape gets
  * a CUDA-graph capture and 5 judge-like cold-L2 replays through replica_core.Timer (graph timings),
  * inside the ncu-profiled region (`torch.cuda.profiler.start/stop`, so prepare and the graph timing
    are NOT profiled): a marker kernel with grid = shape index + 1 and ONE eager kernel_fn call, so
    every kernel of the chain appears once per shape and the raw CSV can be segmented by the marker.

Cache control: the default is `--cache-control none` (steady state inside a replay: x was just written
by the previous kernel and is small, so it can stay in L2 -- which is exactly the question). With
`--cache-control all` ncu flushes before EVERY kernel, which forces every read from DRAM and would
answer "does x come from L2" with a trivial yes. See h200/ncu.sh's caveat for the same point.

usage (the .sh does the ncu invocation): python o3b_decode_bytes.py --parse-dir DIR
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev_common as dc  # noqa: E402
import o3b_reanalyze as rp  # noqa: E402

import replica_core as rc  # noqa: E402

CAND = "h200/candidates/decode_layer/round13/cand_o10k_cz_frozen.py"
PROBLEM = "problems/decode_layer"
SHAPES = "0,1,2,4"  # d1 sliding, d1 full, d16 sliding, d32 sliding (add 10 for v32 sliding)
BIG_MB = 8.0  # a kernel that reads this much is streaming weights, not indexing
PROFILE_SANITY_US = 1000.0  # a decode layer is 82-130 us; anything above this was measured under the profiler


def tokens(case: dict) -> int:
    return int(case.get("batch", 1)) * int(case.get("q_len", 1))


def expected_weight_mb(case: dict) -> tuple[float, float]:
    """(lskc 12-bit, plain BF16) MB of the layer's five projection weights at this shape."""
    t = tokens(case)
    a = sum(dc.case_bytes(case, layer, lskc=True, t=t) for layer in dc.PROJECTIONS)
    b = sum(dc.case_bytes(case, layer, lskc=False, t=t) for layer in dc.PROJECTIONS)
    return a, b


def marker_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def dev1028_marker(x_ptr, v):
        pid = tl.program_id(0)
        tl.store(x_ptr + pid, v)

    return dev1028_marker


# ------------------------------------------------------------------------------------------------ measure
def measure(args) -> int:
    import torch

    out = dc.out_dir("o3b")
    run = dc.Run(PROBLEM, args.cand)
    timer = rc.Timer()
    scored = run.scored()
    idxs = [int(s) for s in args.shapes.split(",") if s]
    prof = args.ncu or __import__("os").environ.get("OKC_DEV1028_NCU") == "1"
    mk = marker_kernel() if prof else None
    mbuf = torch.zeros(32, dtype=torch.int32, device="cuda") if prof else None
    rows = []
    if prof:  # JIT the marker before the first range so its compile is not inside a range
        mk[(1,)](mbuf, 0)
        torch.cuda.synchronize()
    for i in idxs:
        case = scored[i]
        label = rc.case_label(case)
        seed = rc.stable_seed(label)
        t0 = time.time()
        d = run.prob.make_input(case, seed, run.weights)
        static = rc.clone_data(d)
        g, o = rc.capture(lambda: run.side.call(static))
        # outside any profiled range: an ncu-intercepted graph launch is replayed node by node and the
        # event delta then measures the instrumented replay (~350 ms instead of ~0.1 ms)
        vals = [timer.time_graph(g) / 1e3 for _ in range(args.reps)]
        if prof:  # the ncu range contains exactly one eager kernel_fn call (and its shape marker)
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                mk[(i + 1,)](mbuf, i)
                run.side.call(static)
                torch.cuda.synchronize()
            finally:  # never leave a range open: ncu would attribute the next shape to this one
                torch.cuda.profiler.stop()
        med = statistics.median(vals)
        ok = med < PROFILE_SANITY_US
        if not ok:
            dc.log(f"[o3b] WARNING shape {i}: replay median {med:.1f} us is far above a layer "
                   f"({PROFILE_SANITY_US} us) -- the timing was taken inside the profiled range; it is not a "
                   "measurement of the layer and is marked invalid")
        lskc_mb, bf16_mb = expected_weight_mb(case)
        rows.append({"index": i, "label": label, "tokens": tokens(case), "reps": args.reps,
                     "median_us": round(med, 3) if ok else None, "median_us_raw": round(med, 3),
                     "timing_valid": ok, "min_us": round(min(vals), 3), "max_us": round(max(vals), 3),
                     "w_lskc_mb": round(lskc_mb, 1), "w_bf16_mb": round(bf16_mb, 1),
                     "gen_s": round(time.time() - t0, 1)})
        dc.log(f"[{i:2d}] {label:56s} tok={tokens(case):4d} {med:8.2f} us  "
               f"W(lskc)={lskc_mb:6.1f} MB W(bf16)={bf16_mb:6.1f} MB  {time.time() - t0:.0f}s")
    dc.write_json(out / "o3b_graph.json", {"cand": str(run.cand), "env": run.env, "shapes": rows,
                                           "prepare_s": round(run.side.prepare_s, 1)})
    print("\n" + dc.table([[r["index"], r["label"][:50], r["tokens"],
                            f"{r['median_us']:.2f}" if r["median_us"] else "INVALID",
                           f"{r['w_lskc_mb']:.1f}", f"{r['w_bf16_mb']:.1f}"] for r in rows],
                          ["i", "shape", "tok", "graph us", "W lskc MB", "W bf16 MB"], "llrrrr"), flush=True)
    if prof:
        print(f"[o3b] {len(idxs)} profiled ranges closed (one eager kernel_fn call each, marker grid 1.."
              f"{len(idxs)}); ncu report written by the .sh", flush=True)
    else:
        dc.log("[o3b] not under ncu (OKC_DEV1028_NCU unset): graph timings only")
    return 0


# ------------------------------------------------------------------------------------------------ parse
def parse(dirpath: Path, min_mb: float, big_mb: float) -> int:
    """Report the decode kernels of the timed call only: per-shape table from the raw CSV, then the marginal
    rate fit (duration = fixed + bytes/rate) that the DECISION is based on."""
    raw = dirpath / "o3b_raw.csv"
    if not raw.exists():
        dc.log(f"[o3b] ERROR: no {raw} (ncu export missing)")
        return 1
    rows = dc.read_ncu_raw(raw)
    dc.log(f"[o3b] {dc.rel(raw)}: {len(rows)} kernel results")
    if not rows:
        dc.log("[o3b] ERROR: ncu exported no kernel rows -- counters blocked (ERR_NVGPUCTRPERM) or the "
               "profiled range never opened (missing cudaProfilerStart?)")
        return 1
    graph = dc.read_json(dirpath / "o3b_graph.json") if (dirpath / "o3b_graph.json").exists() else {}
    labels = {s["index"]: s for s in graph.get("shapes", [])}

    bad = [(s.get("index"), s.get("median_us_raw")) for s in graph.get("shapes", []) if not s.get("timing_valid", True)]
    for i, v in bad:
        dc.log(f"[o3b] WARNING shape {i}: replay timing {v} us is invalid (measured inside the ncu range)")

    # rows of the timed call only (parser-side exclude list: input generation, the reference, the flush)
    groups, cur, marks = {}, None, 0
    for r in rows:
        name = dc.ncu_row(r)["kernel"]
        if "dev1028_marker" in name:
            marks += 1
            cur = int(dc.num(r.get("launch__grid_size") or r.get("Grid Size") or 0)) - 1
            groups.setdefault(cur, [])
            continue
        if cur is None:
            continue
        if not rp.is_ours(name):
            cur = None  # the timed call is the prefix: it ends where input generation starts
            continue
        groups[cur].append(r)
    if not marks:
        dc.log("[o3b] WARNING no marker rows: the whole report is treated as one shape")
        groups = {0: [r for r in rows if rp.is_ours(dc.ncu_row(r)["kernel"])]}
    dc.log(f"[o3b] {len(rows)} rows -> {sum(len(v) for v in groups.values())} in the timed calls "
           f"({len(groups)} shapes, {marks} markers); the rest was input generation / flush")

    kern_rows, per_shape = [], {}
    for i, rs in sorted(groups.items()):
        t = int(labels.get(i, {}).get("tokens") or 0)
        att = rp.attribute([rp.rec(r) for r in rs], t, rp.bucket_of(t))
        per_shape[i] = {"shapes": labels.get(i, {}), "kernels": [
            {"kernel": r["kernel"], "layer": lay, "expected_mb": exp, "dur_us": r["dur_us"],
             "dram_read_mb": r["rd_mb"], "dram_write_mb": r["wr_mb"], "dram_pct": r["dram_pct"],
             "lts_mb": r["lts_mb"], "tbps": round(rp.tbps(r["rd_mb"], r["dur_us"]), 3)} for r, lay, exp in att]}
        for r, lay, exp in att:
            kern_rows.append([i, r["kernel"][:40], lay, f"{r['rd_mb'] or 0:.2f}",
                              f"{exp:.2f}" if exp else "-", f"{r['dur_us'] or 0:.2f}",
                              f"{rp.tbps(r['rd_mb'], r['dur_us']):.2f}", f"{r['dram_pct'] or 0:.0f}%",
                              f"{r['lts_mb'] or 0:.1f}"])

    print("\n" + dc.table(kern_rows, ["i", "kernel", "layer", "read MB", "expect MB", "us", "TB/s", "dram%",
                                       "L2 MB"], "lllrrrrrr"), flush=True)
    res = rp.analyze(dirpath)
    dc.write_json(dirpath / "o3b_bytes.json", {"per_shape": per_shape, "threshold_tbps": rp.THR_TBPS,
                                              "ceiling_tbps": rp.CEIL_TBPS, "marginal_tbps": res["marginal_tbps"],
                                              "marginal_all_tbps": res["marginal_all_tbps"],
                                              "worst_read_over_expected": res["worst_ratio"],
                                              "fixed_us_per_launch": res["fixed_us"], "live": res["live"],
                                              "md": res["md"]})
    if res["live"]:
        print(f"\nDECISION O3b: projections read {res['worst_ratio']:.2f}x their weights at a marginal "
              f"{res['marginal_tbps']:.2f} TB/s (< {rp.THR_TBPS}) -> projection-bandwidth round is live", flush=True)
    else:
        print(f"\nDECISION O3b: projections read {res['worst_ratio']:.2f}x their weight bytes at a marginal "
              f"{res['marginal_tbps']:.2f} TB/s of the {rp.CEIL_TBPS} TB/s ceiling ({res['fixed_us']:.1f} us "
              f"fixed per launch) -> NO projection-bandwidth headroom; the remaining cost is per-launch ramp, "
              f"which PDL pre-staging already covers. See {res['md']}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=CAND)
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ncu", action="store_true", help="inside ncu: open the profiled region around the calls")
    ap.add_argument("--parse-dir", default="", help="parse <dir>/o3b_raw.csv instead of measuring")
    ap.add_argument("--big-mb", type=float, default=BIG_MB)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.parse_dir:
        return parse(Path(args.parse_dir), 1.0, args.big_mb)
    if args.dry_run:
        out = dc.out_dir("o3b")
        dc.log(f"[dry-run] problem {PROBLEM} candidate {args.cand}, shapes {args.shapes}, {args.reps} replays")
        dc.log("[dry-run] per shape: capture graph -> Timer replays (NOT profiled) -> marker(grid=i+1) + one "
               "eager kernel_fn call inside its own torch.cuda.profiler.start/stop range")
        dc.log(f"[dry-run] output {dc.rel(out)}; the .sh runs ncu --cache-control none --profile-from-start "
               "off (one range per shape, parser keeps only the kernel_fn list in o3b_reanalyze.OURS)")
        return 0
    return measure(args)


if __name__ == "__main__":
    sys.exit(main())
