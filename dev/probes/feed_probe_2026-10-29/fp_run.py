#!/usr/bin/env python3
"""Feed probe run (measurement only): V1 c1b | V2 no-math | V3 pure weight stream (c1b's per-CTA unit lists) |
V4 linear stream (same bytes, one contiguous run), plus extras V3d / V4d (V3 / V4 with a 6-slot ring, box only).

Per judge shape (bs 1 8 16 32 128 256, the judge's own case seeds): untimed trace run of the c1b-equivalent trace build
(output checked against the reference), then CUDA graphs of every arm (3 warmups on a side stream), ROUNDS interleaved
rounds (rotating arm order), each replay after a 256 MB L2 flush (cold L2), CUDA-event timed. Writes raw / summary /
diff CSVs + JSON under h200/results/feed_probe_2026-10-29/ (or results_local/ with --local) and prints the
pre-registered decisions (README.md).

  box:   python3 -u dev/probes/feed_probe_2026-10-29/fp_run.py            (repo root; or fp_jobs.sh run)
  local: OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python dev/probes/feed_probe_2026-10-29/fp_run.py --local
"""
import csv
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_common as C  # noqa: E402  (sets the local build env before torch)
import torch  # noqa: E402
import fp_stream  # noqa: E402

ROUNDS = int(os.environ.get("FP_ROUNDS", "100" if "--local" not in sys.argv else "12"))
WARM = 3
SHAPES = [int(s) for s in os.environ.get("FP_SHAPES", "1,8,16,32,128,256" if not C.LOCAL else "1,8,16").split(",")]
OUT = os.path.join(C.ROOT, "h200", "results", "feed_probe_2026-10-29") if not C.LOCAL else os.path.join(C.HERE, "results_local")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def q(v, p):
    s = sorted(v)
    return statistics.quantiles(s, n=4)[p] if len(s) >= 4 else s[len(s) // 2]


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(WARM):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def main():
    try:
        clk = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        clk = f"n/a ({ex})"
    log(f"FP_START local={C.LOCAL} gpu/clocks: {clk} rounds={ROUNDS} shapes={SHAPES}")
    log("FP_MD5", {os.path.basename(p): C.md5(p)[:8] for p in (C.C1B, C.FPC, fp_stream.__file__, __file__)})
    c1b, fp = C.load_mods()
    dev = torch.device("cuda")
    full = reference_weights()
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    state = c1b.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    log(f"FP_PREPARED grid={G} sfx={sfx}")
    builds = C.all_builds(fp, sfx, SHAPES)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(fp._ext, builds))
    sx = fp_stream.ext()
    log(f"FP_BUILT {len(builds)} probe builds + stream kernel")
    ns_c1b = 1 if C.LOCAL else c1b.MAIN_NS      # c1b's weight ring depth (H200: 3 for every build; WGS_NS = 3)
    arms = ["V1", "V2", "V3", "V4"] + ([] if C.LOCAL else ["V3d", "V4d"])
    scratch2 = c1b._make_scratch(dev)                      # V2's own scratch (its outputs are garbage)
    dbg = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    lin = None
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    os.makedirs(OUT, exist_ok=True)
    raw_rows, summ_rows, diff_rows, res = [], [], [], {"clocks": clk, "grid": G, "rounds": ROUNDS, "local": C.LOCAL, "cases": {}}
    wt = {"wAu": state["w"][10], "wBu": state["w"][11], "wAf": state["w"][8], "wBf": state["w"][9]}
    if len(state["w"]) > 13:
        wt.update({"wAs": state["w"][12], "wBs": state["w"][13]})
    for bs in SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        bdef = C.base_defines(fp, bs, sfx)
        l2h = 0 if "-DOKC_L2H=0" in bdef else 1
        # ---- trace (c1b-equivalent build + address log), twice: the per-CTA lists must repeat
        et = fp._ext(C.trace_defines(fp, bs, sfx))
        lists_runs = []
        for rep in range(2):
            dbg.zero_()
            out_t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
            et.okc_run(state["w"], list(state["scratch"]) + [dbg], x, ids, tw, out_t, state["lo"], state["cnt"], G)
            torch.cuda.synchronize()
            cnt = dbg[:G].cpu().tolist()
            assert max(cnt) <= C.FPT_CAP, f"trace cap {max(cnt)}"
            tab = dbg[G:].view(G, C.FPT_CAP).cpu()
            lists_runs.append([tab[b, :cnt[b]].tolist() for b in range(G)])
        ok_t, msg_t = reference.check_implementation(data, out_t, weights)
        lists = lists_runs[0]
        same_order = lists_runs[0] == lists_runs[1]
        same_sets = [sorted(a) for a in lists_runs[0]] == [sorted(a) for a in lists_runs[1]]
        nunits = sum(len(l) for l in lists)
        nbytes = nunits * fp_stream.UNIT_BYTES
        flat = [a for l in lists for a in l]
        by_t = {k: sum(1 for a in flat if v.data_ptr() <= a < v.data_ptr() + v.numel() * v.element_size()) for k, v in wt.items()}
        uniq = len(set(flat))
        per_cta = [len(l) for l in lists]
        st = {"bs": bs, "build": " ".join(bdef), "l2h": l2h, "units": nunits, "bytes_MB": round(nbytes / 1e6, 2),
              "unique_units": uniq, "units_by_tensor": by_t, "unaccounted_units": nunits - sum(by_t.values()),
              "units_per_cta_min_med_max": [min(per_cta), statistics.median(per_cta), max(per_cta)],
              "trace_build_ref_ok": bool(ok_t), "trace_repeat_same_order": same_order, "trace_repeat_same_sets": same_sets}
        log(f"FP_TRACE bs{bs}: " + json.dumps(st))
        if not ok_t:
            log(f"FP_TRACE_REF_FAIL bs{bs}: {msg_t}")
        # ---- V1 correctness on this case
        out1 = c1b.kernel_fn(data, state)
        ok1, msg1 = reference.check_implementation(data, out1, weights)
        st["v1_ref_ok"] = bool(ok1)
        if not ok1:
            log(f"FP_V1_REF_FAIL bs{bs}: {msg1}")
        # ---- arms
        a3, o3 = fp_stream.csr(lists, dev)
        if lin is None or lin.numel() * 4 < nbytes:
            lin = torch.randint(0, 2**31 - 1, (max(nbytes, 760 * 1024 * 1024) // 4,), dtype=torch.int32, device=dev)
        a4, o4 = fp_stream.csr(fp_stream.linear_lists(lin.data_ptr(), nunits, G), dev)
        e2 = fp._ext(C.v2_defines(fp, bs, sfx))
        out2 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
        fns = {
            "V1": lambda: c1b.kernel_fn(data, state),
            "V2": lambda: e2.okc_run(state["w"], scratch2, x, ids, tw, out2, state["lo"], state["cnt"], G),
            "V3": lambda: sx.fp_stream_run(a3, o3, sink, G, ns_c1b, l2h),
            "V4": lambda: sx.fp_stream_run(a4, o4, sink, G, ns_c1b, l2h),
            "V3d": lambda: sx.fp_stream_run(a3, o3, sink, G, 6, l2h),
            "V4d": lambda: sx.fp_stream_run(a4, o4, sink, G, 6, l2h),
        }
        graphs = {a: graph(fns[a]) for a in arms}
        times = {a: [] for a in arms}
        for r in range(ROUNDS):
            order = arms[r % len(arms):] + arms[:r % len(arms)]
            for a in order:
                flush.add_(1)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                graphs[a].replay()
                e1.record()
                torch.cuda.synchronize()
                us = e0.elapsed_time(e1) * 1000.0
                times[a].append(us)
                raw_rows.append([bs, a, r, round(us, 3)])
        t = {a: statistics.median(v) for a, v in times.items()}
        row = {"stats": st, "median_us": {a: round(v, 2) for a, v in t.items()},
               "iqr_us": {a: round(q(v, 2) - q(v, 0), 2) for a, v in times.items()},
               "TBps": {a: round(nbytes / (t[a] * 1e-6) / 1e12, 3) for a in arms}}
        for a in arms:
            v = times[a]
            summ_rows.append([bs, a, round(t[a], 3), round(q(v, 0), 3), round(q(v, 2), 3), round(min(v), 3), round(max(v), 3),
                              len(v), nbytes, row["TBps"][a]])
        pairs = {"V1-V2": ("V1", "V2"), "V2-V3": ("V2", "V3"), "V3-V4": ("V3", "V4"), "V1-V3": ("V1", "V3")}
        if "V3d" in arms:
            pairs.update({"V3-V3d": ("V3", "V3d"), "V4-V4d": ("V4", "V4d"), "V3d-V4d": ("V3d", "V4d")})
        row["paired_diff_us"] = {}
        for k, (a, b) in pairs.items():
            d = [x_ - y_ for x_, y_ in zip(times[a], times[b])]  # same round = same flush / clock neighbourhood
            md = statistics.median(d)
            row["paired_diff_us"][k] = [round(md, 2), round(q(d, 0), 2), round(q(d, 2), 2)]
            diff_rows.append([bs, k, round(md, 3), round(q(d, 0), 3), round(q(d, 2), 3), len(d)])
        res["cases"][f"bs{bs}"] = row
        log(f"FP_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "iqr_us", "TBps", "paired_diff_us")}))
        del graphs
        torch.cuda.empty_cache()
        write(res, raw_rows, summ_rows, diff_rows)  # after every case: a later hang still leaves the earlier shapes
    table(res)
    log(f"FP_DONE {OUT} ({'LOCAL sm_120: iteration only, not H200 numbers' if C.LOCAL else 'H200'})")


def write(res, raw_rows, summ_rows, diff_rows):
    tag = "local" if C.LOCAL else "h200"
    with open(os.path.join(OUT, f"fp_raw_{tag}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["bs", "arm", "round", "us"]] + raw_rows)
    with open(os.path.join(OUT, f"fp_summary_{tag}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["bs", "arm", "median_us", "p25_us", "p75_us", "min_us", "max_us", "n", "weight_bytes",
                                  "eff_TBps"]] + summ_rows)
    with open(os.path.join(OUT, f"fp_diffs_{tag}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["bs", "diff", "median_paired_us", "p25_us", "p75_us", "n"]] + diff_rows)
    res["decisions"] = decisions(res)
    res["elapsed_s"] = round(time.time() - T0, 1)
    with open(os.path.join(OUT, f"fp_{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


def reference_weights():
    return C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")


def decisions(res):
    cs = res["cases"]

    def d(bs, k):
        r = cs.get(f"bs{bs}")
        return None if r is None else r["paired_diff_us"][k][0]
    a = {bs: d(bs, "V2-V3") for bs in (1, 8, 16, 32)}
    b = {bs: d(bs, "V3-V4") for bs in (16, 32)}
    out = {"V2-V3_us": a, "V3-V4_us": b, "V1-V2_us": {k: v["paired_diff_us"]["V1-V2"][0] for k, v in cs.items()}}
    if all(v is not None for v in a.values()):
        out["rule_A_drop_barrier_free"] = all(v < 1.5 for v in a.values())
    if all(v is not None for v in b.values()):
        out["rule_B_open_repack_lane_either"] = any(v >= 5.0 for v in b.values())
        out["rule_B_open_repack_lane_both"] = all(v >= 5.0 for v in b.values())
    return out


def table(res):
    arms = list(next(iter(res["cases"].values()))["median_us"])
    print("\n| bs | MB | " + " | ".join(f"{a} µs" for a in arms) + " | V1−V2 math | V2−V3 sync/route | V3−V4 order | "
          + " | ".join(f"{a} TB/s" for a in arms) + " |", flush=True)
    print("|---" * (3 + 2 * len(arms) + 3) + "|", flush=True)
    for k, r in res["cases"].items():
        p = r["paired_diff_us"]
        print(f"| {k} | {r['stats']['bytes_MB']} | " + " | ".join(str(r["median_us"][a]) for a in arms)
              + f" | {p['V1-V2'][0]} | {p['V2-V3'][0]} | {p['V3-V4'][0]} | " + " | ".join(str(r["TBps"][a]) for a in arms) + " |",
              flush=True)
    print("FP_DECISIONS " + json.dumps(res["decisions"]), flush=True)


if __name__ == "__main__":
    reference = C.reference
    main()
