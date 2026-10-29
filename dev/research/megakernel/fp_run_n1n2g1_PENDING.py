#!/usr/bin/env python3
"""Feed probe run (measurement only): V1 c1b | V2 no-math | V2f no-math + no final pass | V3 pure weight stream (c1b's
per-CTA unit lists) | V4 linear stream (same bytes, one contiguous run, equal per-CTA chunks) | V4b linear stream with
c1b's per-CTA unit counts, plus extras V3d / V4d (V3 / V4 with a 6-slot ring, box only).
Equivalence (29zg / REVIEW_opus1 M2): every arm's unit count, bytes and unit-order hash are logged per shape (FP_EQUIV);
V2's order comes from its own trace build (V2 + -DOKC_FPT=1) and must equal c1b's trace.
S3: FP_PROC=<k> tags the result files _p<k> (fp_jobs.sh run runs FP_PROCS=2 processes in sequence); --agree compares them.

Per judge shape (bs 1 8 16 32 128 256, the judge's own case seeds): untimed trace run of the c1b-equivalent trace build
(output checked against the reference), then CUDA graphs of every arm (3 warmups on a side stream), ROUNDS interleaved
rounds (rotating arm order), each replay after a 256 MB L2 flush (cold L2), CUDA-event timed. Writes raw / summary /
diff CSVs + JSON under h200/results/feed_probe_2026-10-29/ (or results_local/ with --local) and prints the
pre-registered decisions (README.md).

  box:   python3 -u dev/probes/feed_probe_2026-10-29/fp_run.py            (repo root; or fp_jobs.sh run)
  local: OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python dev/probes/feed_probe_2026-10-29/fp_run.py --local
  agree: python3 dev/probes/feed_probe_2026-10-29/fp_run.py --agree   (after the FP_PROCS runs)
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
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['FP_PROC']}" if os.environ.get("FP_PROC") else "")
T0 = time.time()
NEGTEST = os.environ.get("FP_NEGTEST", "")   # "ref" | "repeat": local negative tests of N1 / N2 only; unset on the box
if NEGTEST and not C.LOCAL:   # G1 (KernelLab 29zi): a forced failure must never reach a box run
    raise SystemExit(f"FP_NEGTEST={NEGTEST!r} is a local-only negative test (needs --local); unset it on the box")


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
    arms = ["V1", "V2", "V2f", "V3", "V4", "V4b"] + ([] if C.LOCAL else ["V3d", "V4d"])
    scratch2 = c1b._make_scratch(dev)                      # V2's own scratch (its outputs are garbage)
    dbg = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    lin = None
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    os.makedirs(OUT, exist_ok=True)
    raw_rows, summ_rows, diff_rows, res = [], [], [], {"clocks": clk, "grid": G, "rounds": ROUNDS, "local": C.LOCAL, "tag": TAG,
                                                       "shapes": SHAPES, "cases": {}}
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
        if NEGTEST == "ref":     # negative test only: force a trace-build reference failure
            ok_t, msg_t = False, "FP_NEGTEST forced"
        lists = lists_runs[0]
        same_order = lists_runs[0] == lists_runs[1]
        if NEGTEST == "repeat":  # negative test only: force a non-repeating trace
            same_order = False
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
        # ---- V2's own unit order (M2): V2 + trace build, on V2's scratch; must equal c1b's trace
        h1 = fp_stream.order_hash(lists)
        e2t = fp._ext(C.v2trace_defines(fp, bs, sfx))
        dbg.zero_()
        out_2t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        e2t.okc_run(state["w"], list(scratch2) + [dbg], x, ids, tw, out_2t, state["lo"], state["cnt"], G)
        torch.cuda.synchronize()
        cnt2 = dbg[:G].cpu().tolist()
        assert max(cnt2) <= C.FPT_CAP, f"V2 trace cap {max(cnt2)}"
        tab2 = dbg[G:].view(G, C.FPT_CAP).cpu()
        lists2 = [tab2[b, :cnt2[b]].tolist() for b in range(G)]
        st["v2_order_same"] = lists2 == lists
        st["v2_sets_same"] = [sorted(a) for a in lists2] == [sorted(a) for a in lists]
        if not st["v2_order_same"]:
            log(f"FP_V2_ORDER_DIFF bs{bs}: V2 units {sum(map(len, lists2))} vs c1b {nunits}, sets_same={st['v2_sets_same']}"
                " -> V2-based diffs at this shape are NOT order-equivalent")
        # ---- V1 correctness on this case
        out1 = c1b.kernel_fn(data, state)
        ok1, msg1 = reference.check_implementation(data, out1, weights)
        st["v1_ref_ok"] = bool(ok1)
        st["ref_ok"] = st["v1_ref_ok"] and st["trace_build_ref_ok"]   # N2
        if not ok1:
            log(f"FP_V1_REF_FAIL bs{bs}: {msg1}")
        # ---- arms
        t3, s3 = fp_stream.table(lists, dev)
        if lin is None or lin.numel() * 4 < nbytes:
            lin = torch.randint(0, 2**31 - 1, (max(nbytes, 760 * 1024 * 1024) // 4,), dtype=torch.int32, device=dev)
        lists4 = fp_stream.linear_lists(lin.data_ptr(), nunits, G)
        lists4b = fp_stream.linear_lists_counts(lin.data_ptr(), per_cta)
        t4, s4 = fp_stream.table(lists4, dev)
        t4b, s4b = fp_stream.table(lists4b, dev)
        lists3_dev = fp_stream.lists_from_table(t3.cpu().tolist(), s3, G)  # what V3 will actually replay
        assert lists3_dev == lists, "V3 table != c1b trace"

        def eq(ls, src):
            u = sum(len(l) for l in ls)
            return {"units": u, "bytes": u * fp_stream.UNIT_BYTES, "order_hash": fp_stream.order_hash(ls),
                    "per_cta_min_max": [min(map(len, ls)), max(map(len, ls))], "source": src}
        equiv = {"V1": eq(lists, "c1b trace build (c1b + FPT_REC only; SASS: + STG/ATOMG)"),
                 "V2": eq(lists2, "V2 trace build (V2 + FPT_REC)"),
                 "V2f": dict(eq(lists2, "= V2: the FPNOFIN region has no weight TMA site (make_probe.py assert)")),
                 "V3": eq(lists3_dev, "device table read back"),
                 "V4": eq(lists4, "contiguous, equal per-CTA chunks"),
                 "V4b": eq(lists4b, "contiguous, c1b per-CTA counts")}
        equiv["V3d"], equiv["V4d"] = dict(equiv["V3"], ring=6), dict(equiv["V4"], ring=6)
        equiv = {a: equiv[a] for a in arms}
        st["equiv"] = equiv
        st["equiv_ok"] = (st["trace_repeat_same_order"] and st["v2_order_same"]  # N1: trace must repeat
                          and equiv["V3"]["order_hash"] == equiv["V1"]["order_hash"]
                          and len({equiv[a]["bytes"] for a in arms}) == 1
                          and [len(l) for l in lists4b] == per_cta)
        log(f"FP_EQUIV bs{bs}: ok={st['equiv_ok']} " + json.dumps({a: [v["units"], v["bytes"], v["order_hash"]] for a, v in equiv.items()}))
        e2 = fp._ext(C.v2_defines(fp, bs, sfx))
        e2f = fp._ext(C.v2f_defines(fp, bs, sfx))
        out2 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
        fns = {
            "V1": lambda: c1b.kernel_fn(data, state),
            "V2": lambda: e2.okc_run(state["w"], scratch2, x, ids, tw, out2, state["lo"], state["cnt"], G),
            "V2f": lambda: e2f.okc_run(state["w"], scratch2, x, ids, tw, out2, state["lo"], state["cnt"], G),
            "V3": lambda: sx.fp_stream_run(t3, s3, sink, G, ns_c1b, l2h),
            "V4": lambda: sx.fp_stream_run(t4, s4, sink, G, ns_c1b, l2h),
            "V4b": lambda: sx.fp_stream_run(t4b, s4b, sink, G, ns_c1b, l2h),
            "V3d": lambda: sx.fp_stream_run(t3, s3, sink, G, 6, l2h),
            "V4d": lambda: sx.fp_stream_run(t4, s4, sink, G, 6, l2h),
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
        pairs = {"V1-V2": ("V1", "V2"), "V2-V3": ("V2", "V3"), "V3-V4": ("V3", "V4"), "V1-V3": ("V1", "V3"),
                 "V2-V2f": ("V2", "V2f"), "V2f-V3": ("V2f", "V3"), "V3-V4b": ("V3", "V4b"), "V4b-V4": ("V4b", "V4")}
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
    tag = TAG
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
    """pre-registered rules (README). Rule A on V2f-V3 (M1: the final is not barrier-free-recoverable); Rule B on V3-V4b
    (S1: order / layout without c1b's per-CTA imbalance), reading "both" = bs16 AND bs32 (S2). A rule is only valid if
    the arms were equivalent (FP_EQUIV ok) at every shape it reads."""
    cs = res["cases"]

    def d(bs, k):
        r = cs.get(f"bs{bs}")
        return None if r is None else r["paired_diff_us"][k][0]

    def eqok(shapes):   # N2: a V1 / trace-build reference failure also invalidates the rule
        return all(cs.get(f"bs{bs}", {}).get("stats", {}).get("equiv_ok", False)
                   and cs.get(f"bs{bs}", {}).get("stats", {}).get("ref_ok", False) for bs in shapes)
    a = {bs: d(bs, "V2f-V3") for bs in (1, 8, 16, 32)}
    b = {bs: d(bs, "V3-V4b") for bs in (16, 32)}
    out = {"V2f-V3_us": a, "V3-V4b_us": b,
           "info_V2-V3_us": {bs: d(bs, "V2-V3") for bs in (1, 8, 16, 32)},
           "info_V2-V2f_final_us": {k: v["paired_diff_us"]["V2-V2f"][0] for k, v in cs.items()},
           "info_V3-V4_us": {bs: d(bs, "V3-V4") for bs in (16, 32)},
           "info_V4b-V4_imbalance_us": {bs: d(bs, "V4b-V4") for bs in (16, 32)},
           "V1-V2_us": {k: v["paired_diff_us"]["V1-V2"][0] for k, v in cs.items()},
           "equiv_ok": {k: v["stats"].get("equiv_ok") for k, v in cs.items()},
           "ref_ok": {k: v["stats"].get("ref_ok") for k, v in cs.items()}}
    if all(v is not None for v in a.values()):
        out["rule_A_drop_barrier_free"] = all(v < 1.5 for v in a.values()) if eqok((1, 8, 16, 32)) else "INVALID (equiv/ref)"
    if all(v is not None for v in b.values()):
        out["rule_B_open_repack_lane"] = all(v >= 5.0 for v in b.values()) if eqok((16, 32)) else "INVALID (equiv/ref)"
    return out


def agree():
    """S3: the decision needs every process on the same side of each threshold"""
    import glob
    fs = sorted(glob.glob(os.path.join(OUT, f"fp_{'local' if C.LOCAL else 'h200'}_p*.json")))
    rs = [json.load(open(f)) for f in fs]
    print("FP_AGREE files:", [(os.path.basename(f), r.get("rounds"), r.get("shapes")) for f, r in zip(fs, rs)], flush=True)
    if len(rs) < 2:
        print("FP_AGREE FAIL: fewer than 2 process results", flush=True)
        return 1
    out = {}
    for k in ("rule_A_drop_barrier_free", "rule_B_open_repack_lane"):
        v = [r["decisions"].get(k) for r in rs]
        out[k] = v[0] if len(set(map(str, v))) == 1 else f"DISAGREE {v}"
    out["V2f-V3_us"] = [r["decisions"].get("V2f-V3_us") for r in rs]
    out["V3-V4b_us"] = [r["decisions"].get("V3-V4b_us") for r in rs]
    out["equiv_ok"] = [r["decisions"].get("equiv_ok") for r in rs]
    out["ref_ok"] = [r["decisions"].get("ref_ok") for r in rs]
    bad = any(e is not True for r in rs for e in r["decisions"].get("equiv_ok", {}).values())
    bad_ref = any(e is not True for r in rs for e in r["decisions"].get("ref_ok", {}).values())   # N2
    print("FP_AGREE " + json.dumps(out), flush=True)
    if bad:   # an arm was not byte/order-equivalent: the probe is broken, not the hypothesis -> fail the job loudly
        print("FP_AGREE FAIL: equivalence check failed in some process/shape (see FP_EQUIV lines)", flush=True)
        return 1
    if bad_ref:   # N2: V1 or the trace build missed the reference -> the probe is broken
        print("FP_AGREE FAIL: reference check failed in some process/shape (see FP_V1_REF_FAIL / FP_TRACE_REF_FAIL)", flush=True)
        return 1
    return 0


def table(res):
    arms = list(next(iter(res["cases"].values()))["median_us"])
    print("\n| bs | MB | " + " | ".join(f"{a} µs" for a in arms) + " | V1−V2 math | V2−V2f final | V2f−V3 sync/route (A)"
          " | V3−V4b order (B) | V4b−V4 imbalance | " + " | ".join(f"{a} TB/s" for a in arms) + " |", flush=True)
    print("|---" * (2 + 2 * len(arms) + 5) + "|", flush=True)
    for k, r in res["cases"].items():
        p = r["paired_diff_us"]
        print(f"| {k} | {r['stats']['bytes_MB']} | " + " | ".join(str(r["median_us"][a]) for a in arms)
              + f" | {p['V1-V2'][0]} | {p['V2-V2f'][0]} | {p['V2f-V3'][0]} | {p['V3-V4b'][0]} | {p['V4b-V4'][0]} | "
              + " | ".join(str(r["TBps"][a]) for a in arms) + " |",
              flush=True)
    print("FP_DECISIONS " + json.dumps(res["decisions"]), flush=True)


if __name__ == "__main__":
    reference = C.reference
    if "--agree" in sys.argv:
        sys.exit(agree())
    main()
