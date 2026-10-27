"""O5b -- bf16 byte model: does the pooler re-read x from DRAM, or does x stay in L2?

DEV_SESSION O5b: "ncu dram__bytes_read.sum vs lts__t_bytes.sum on pooler m=16, m=32, m=256 (board
kernels, cold L2) -- settles whether x re-reads hit DRAM (IDEAS_bf16 headline; Grok: L2 hits)".

One process for all three shapes. Per shape: a CUDA-graph capture + 5 judge-like cold-L2 replays
(graph timings), then inside the ncu region (`torch.cuda.profiler.start/stop`) a marker kernel with
grid = shape index + 1 and ONE eager kernel_fn call.

The comparison the headline needs is dram_read against the weights the route actually stores:
  * pooler m=16 / m=32: 12-bit lskc weights, 0.75 B/elem -> 50.33 MB (67.11 MB of BF16, 4-bit scales)
  * pooler m=256:       plain BF16 weights -> 67.11 MB
x is m x 8192 BF16 = 0.25 / 0.5 / 4 MB, i.e. the whole difference we are looking for.
dram_read - W_expected ~= 0  -> x came from L2 (the previous kernel wrote it, it fits easily).
dram_read - W_expected ~= x  -> x was re-read from DRAM.

Cache control defaults to `none` (steady state inside a replay). `OKC_DEV1028_CC=all` flushes before
every kernel and therefore forces every read from DRAM: that variant only shows the cold upper bound.

usage (the .sh does the ncu invocation): python o5b_pooler_bytes.py --parse-dir DIR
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

import replica_core as rc  # noqa: E402

CAND = "h200/candidates/bf16_proj/board1027/r11b_cand_r11_b.py"
PROBLEM = "."
LAYER = "pooler"
# (m, weight MB the route stores at that m) -- problems/bf16 docs: 50.33 MB lskc at m 16/32, 67.11 MB BF16 at m>=128
CASES = ((16, 50.33), (32, 50.33), (256, 67.11))
CRIT = 0.5  # a residual >= 0.5 x x_bytes counts as "x came from DRAM"


def marker_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def dev1028_marker(x_ptr, v):
        pid = tl.program_id(0)
        tl.store(x_ptr + pid, v)

    return dev1028_marker


def measure(args) -> int:
    import torch

    out = dc.out_dir("o5b")
    run = dc.Run(PROBLEM, args.cand)
    timer = rc.Timer()
    prof = args.ncu or __import__("os").environ.get("OKC_DEV1028_NCU") == "1"
    mk = marker_kernel() if prof else None
    mbuf = torch.zeros(32, dtype=torch.int32, device="cuda") if prof else None
    rows = []
    for i, (m, w_mb) in enumerate(CASES):
        case = {"layer": LAYER, "m": m, "load": f"adhoc o5b {m}", "weight": 1}
        seed = rc.stable_seed(f"o5b {LAYER} m{m}")
        t0 = time.time()
        d = run.prob.make_input(case, seed, run.weights)
        static = rc.clone_data(d)
        g, o = rc.capture(lambda: run.side.call(static))
        vals = [timer.time_graph(g) / 1e3 for _ in range(args.reps)]
        ok, msg = run.check(d, o, static)
        if prof:
            # one ncu range = exactly one eager kernel_fn call. The marker (grid = i+1) and the graph
            # replays above stay outside it, so the profile holds no flush, no make_input, no check.
            mk[(i + 1,)](mbuf, i)
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            run.side.call(static)
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
        x_mb = m * dc.PROJECTIONS[LAYER][1] * 2 / 2 ** 20
        rows.append({"index": i, "m": m, "median_us": round(statistics.median(vals), 3),
                     "w_expected_mb": w_mb, "x_mb": round(x_mb, 3), "check": bool(ok), "msg": msg[:160],
                     "gen_s": round(time.time() - t0, 1)})
        dc.log(f"[{i}] pooler m={m:<4d} {statistics.median(vals):8.2f} us  W {w_mb} MB + x {x_mb:.2f} MB  "
               f"check={'ok' if ok else 'FAIL'}")
    dc.write_json(out / "o5b_graph.json", {"cand": str(run.cand), "env": run.env, "cases": rows,
                                           "prepare_s": round(run.side.prepare_s, 1)})
    print("\n" + dc.table([[r["index"], r["m"], f"{r['median_us']:.2f}", r["w_expected_mb"], f"{r['x_mb']:.2f}",
                           "ok" if r["check"] else "FAIL"] for r in rows],
                          ["i", "m", "graph us", "W MB", "x MB", "check"], "lrrrrl"), flush=True)
    if not prof:
        dc.log("[o5b] not under ncu (OKC_DEV1028_NCU unset): graph timings only")
    return 0


def parse(dirpath: Path) -> int:
    raw = dirpath / "o5b_raw.csv"
    if not raw.exists():
        dc.log(f"[o5b] ERROR: no {raw}")
        return 1
    rows = dc.read_ncu_raw(raw)
    dc.log(f"[o5b] {dc.rel(raw)}: {len(rows)} kernel results")
    if not rows:
        dc.log("[o5b] ERROR: no kernel rows -- counters blocked (ERR_NVGPUCTRPERM) or the region never opened")
        return 1
    graph = dc.read_json(dirpath / "o5b_graph.json") if (dirpath / "o5b_graph.json").exists() else {}
    cases = {c["index"]: c for c in graph.get("cases", [])}
    groups: dict[int, list[dict]] = {}
    cur = None
    for r in rows:
        if "dev1028_marker" in r.get("Kernel Name", ""):
            cur = int(dc.num(r.get("launch__grid_size") or r.get("Grid Size") or 0)) - 1
            groups.setdefault(cur, [])
            continue
        if cur is not None:
            groups[cur].append(r)
    if not groups:
        dc.log("[o5b] no marker rows: one group for the whole report")
        groups = {0: rows}

    tab, res = [], {}
    for i, rs in sorted(groups.items()):
        agg: dict[str, list[dict]] = {}
        for r in rs:
            agg.setdefault(dc.ncu_row(r)["kernel"], []).append(dc.ncu_row(r))
        kern = {}
        for name, lst in agg.items():
            mean = {k: statistics.fmean([x[k] for x in lst if x[k] is not None]) if any(
                x[k] is not None for x in lst) else None for k in ("dur_us", "dram_read_mb", "lts_mb", "dram_pct")}
            kern[name] = {"kernel": name, "passes": len(lst), "grid": lst[0]["grid"], **mean}
        c = cases.get(i, {})
        tot_mb = sum(v["dram_read_mb"] or 0 for v in kern.values())
        lts_mb = sum(v["lts_mb"] or 0 for v in kern.values())
        w_mb = c.get("w_expected_mb")
        x_mb = c.get("x_mb")
        # the pooler projection = the row closest to its weight bytes; the total would also carry whatever
        # else the eager call launches (and, with a wide range, the next shape's flush/replays)
        pool = (min(kern.values(), key=lambda v: abs((v["dram_read_mb"] or 0) - w_mb))
                if w_mb is not None and kern else None)
        resid = ((pool["dram_read_mb"] or 0) - w_mb) if pool else None
        res[i] = {"m": c.get("m"), "kernels": kern, "dram_read_mb": round(tot_mb, 2),
                  "lts_mb": round(lts_mb, 2), "w_expected_mb": w_mb, "x_mb": x_mb,
                  "residual_mb": round(resid, 2) if resid is not None else None,
                  "pooler_mb": round(pool["dram_read_mb"], 2) if pool else None,
                  "pooler_kernel": pool["kernel"] if pool else None,
                  "residual_frac_of_x": round(resid / x_mb, 3) if (resid is not None and x_mb) else None}
        for v in sorted(kern.values(), key=lambda v: -(v["dram_read_mb"] or 0))[:3]:
            tab.append([i, c.get("m", "-"), v["kernel"][:40], f"{v['dram_read_mb'] or 0:.1f}",
                        f"{v['lts_mb'] or 0:.1f}", f"{v['dur_us'] or 0:.1f}", f"{v['dram_pct'] or 0:.0f}%",
                        v["passes"]])
        tab.append([i, c.get("m", "-"), "== total", f"{tot_mb:.2f}", f"{lts_mb:.2f}", "", "", ""])
        tab.append([i, c.get("m", "-"), f"   W expected / x", f"{w_mb}", f"x {x_mb}", "", "", ""])
    print("\n" + dc.table(tab, ["i", "m", "kernel", "DRAM MB", "L2 MB", "us", "dram%", "passes"],
                          "llrrrrrr"), flush=True)
    print("\n" + dc.table([[i, r["m"], r["w_expected_mb"], r["x_mb"], r.get("pooler_mb"), r["residual_mb"],
                            f"{r['residual_frac_of_x']:.2f}" if r["residual_frac_of_x"] is not None else "-",
                            "DRAM" if (r["residual_frac_of_x"] or 0) >= CRIT else "L2"]
                           for i, r in sorted(res.items())],
                          ["i", "m", "W MB", "x MB", "DRAM read MB", "read-W", "of x", "x from"], "lrrrrrrl"),
          flush=True)
    dc.write_json(dirpath / "o5b_bytes.json", {"per_shape": res, "crit": CRIT})
    dram = [r for r in res.values() if (r["residual_frac_of_x"] or 0) >= CRIT]
    if not res:
        print("\nDECISION O5b: no shapes parsed", flush=True)
        return 0
    worst = max(res.values(), key=lambda r: r["residual_frac_of_x"] or -9)
    if dram:
        print(f"\nDECISION O5b: x IS re-read from DRAM at {len(dram)}/{len(res)} shapes "
              f"(worst m={worst['m']}: read-W = {worst['residual_mb']} MB = "
              f"{worst['residual_frac_of_x']:.2f}x x) -> the IDEAS_bf16 headline holds", flush=True)
    else:
        print(f"\nDECISION O5b: x stays in L2 at every shape (worst m={worst['m']}: read-W = "
              f"{worst['residual_mb']} MB = {worst['residual_frac_of_x']:.2f}x x, < {CRIT}) -> Grok is right, "
              "the extra DRAM traffic is not x; the headline needs a different mechanism", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=CAND)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ncu", action="store_true")
    ap.add_argument("--parse-dir", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.parse_dir:
        return parse(Path(args.parse_dir))
    if args.dry_run:
        out = dc.out_dir("o5b")
        dc.log(f"[dry-run] problem {PROBLEM} candidate {args.cand}")
        dc.log("[dry-run] marker outside, one profiler range per m around ONE eager kernel_fn call")
        for m, w in CASES:
            dc.log(f"[dry-run] pooler m={m:<4d} W expected {w} MB, x {m * 8192 * 2 / 2 ** 20:.2f} MB, "
                   f"marker grid {CASES.index((m, w)) + 1}")
        dc.log(f"[dry-run] output {dc.rel(out)}; ncu --graph-profiling node --cache-control none "
               "--profile-from-start off")
        return 0
    return measure(args)


if __name__ == "__main__":
    sys.exit(main())
