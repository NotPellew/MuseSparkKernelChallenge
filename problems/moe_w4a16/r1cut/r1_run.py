#!/usr/bin/env python3
"""R1-lite (KernelLab zzg, 2026-10-29): falsifier arm for zx R1 (complementary A / B cut), bs 8 / 16 (TINY2 / MID).
Measurement only. Same method as round3/r3_run.py (whose helpers it imports unchanged): READ-ONLY 256 MB flush before
every timed CUDA-graph replay, interleaved arms (rotating order every round), the judge's case seeds, every output through
reference.check_implementation. Outputs h200/results/r1cut/ (local: problems/moe_w4a16/r1cut/results_local/).

  arms   r1_c1b.py (make_r1.py) arms, R1_PROC=k tags the process (jobs_r1.sh runs 2 processes):
           V1n  c1b (default build of r1_c1b = c1b device code)     V1s  V1n + OKC_STP=1
           V1r  V1n + OKC_R1C=1 (R1-lite)                            V1rs V1r + OKC_STP=1
         bs1 is not run: its TINY build is TG (OKC_UR), which R1-lite does not touch.
  --decide  verdict -> decide.txt

RULES, registered 2026-10-29 ~22:50 CET (KernelLab zzg), before any data:
  R1 GO     paired median (V1r - V1n) <= -0.4 us at bs16 AND <= +0.3 us at bs8, in every process (>= 2), AND the V1rs
            stamps show max over CTAs of (A units + B units) (slots 28 + 29) == ceil((nA + nB) / G) at bs8 and bs16
            (the cut did what it should), AND V1s's max is ceil + 1 at bs16 (the routing really had the coinciding round-up).
  R1 STOP   paired median (V1r - V1n) > -0.2 us at bs16, or > +0.5 us at bs8, in any process.
  INCONCLUSIVE otherwise.  INVALID (overrides every verdict, STOP included; amended 2026-10-29 23:10 per Kimi review,
            before any data): any V1r / V1rs reference failure, missing stamps, a unit-count check failure.
            INVALID (no GO only): V1r STACK / LOCAL above V1n (REG not gated:
            1 persistent CTA per SM, judge image V1r = 145 / 147 vs V1n 149 / 153), or an unsteady clock (round 3's rule: median >= 1700 MHz, min >=
            median - 60 inside the timed windows; jobs_r1.sh samples every 200 ms).
  Reported, not gated: per-CTA B-done spread (slot 3, max - median) V1rs vs V1s, the end (slot 5 max) V1rs - V1s.
  A GO only earns folding OKC_R1C into the next stack build (re-measured there); it is never a candidate by itself.

  box:   bash problems/moe_w4a16/r1cut/jobs_r1.sh arms
  local: dev/gpurun timeout 1800 .venv-judge/bin/python problems/moe_w4a16/r1cut/r1_run.py arms --local
"""
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "round3"))
import r3_run as R  # noqa: E402  (log, cta_dump, clock_check, S = stp_run, B = r2b_run, C = fp_common)
S, B, C = R.S, R.B, R.C

PROBE = os.path.join(HERE, "r1_c1b.py")
PROBE_MD5 = os.environ.get("R1_MD5", "")
ROUNDS = int(os.environ.get("R1_ROUNDS", "150" if not C.LOCAL else "6"))
SHAPES = [int(s) for s in os.environ.get("R1_SHAPES", "8,16").split(",")]
OUT = os.path.join(C.ROOT, "h200", "results", "r1cut") if not C.LOCAL else os.path.join(HERE, "results_local")
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['R1_PROC']}" if os.environ.get("R1_PROC") else "")
W = S.W
STAMPED = ("V1s", "V1rs")
GO16, MAX8, STOP16, STOP8 = -0.4, 0.3, -0.2, 0.5
G_UNITS = {8: None, 16: None}
log = R.log


def arm_defs(mod, M, sfx):
    b = C.base_defines(mod, M, sfx)
    assert "-DOKC_WGS=1" not in b and "-DOKC_UR=1" not in b and "-DOKC_WS=1" in b, b
    st, sf, r1 = ("-DOKC_STP=1",), tuple(sfx), ("-DOKC_R1C=1",)
    return {"V1n": b + sf, "V1s": b + st + sf, "V1r": b + r1 + sf, "V1rs": b + r1 + st + sf}


def all_builds(mod, sfx, shapes):
    out = []
    for M in shapes:
        for d in arm_defs(mod, M, sfx).values():
            if d not in out:
                out.append(d)
    return out


def run_arms():
    import torch
    import numpy as np
    md5 = C.md5(PROBE)
    clk = B.env_info()
    log(f"R1_START local={C.LOCAL} {clk} rounds={ROUNDS} shapes={SHAPES} r1_c1b {md5[:8]}")
    if PROBE_MD5:
        assert md5.startswith(PROBE_MD5), f"r1_c1b.py md5 {md5} != pinned {PROBE_MD5}"
    mod = C.load(PROBE, "r1p")
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    if C.LOCAL:
        del full
        torch.cuda.empty_cache()
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    log(f"R1_PREPARED grid={G} sfx={sfx} gpu_mem_alloc_GiB={torch.cuda.memory_allocated() / 2**30:.2f}")
    builds = all_builds(mod, sfx, SHAPES)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 if C.LOCAL else 4) as ex:
        list(ex.map(mod._ext, builds))
    res_use = {f"bs{M}_{a}": B.res_usage(mod._ext(d)) for M in SHAPES for a, d in arm_defs(mod, M, sfx).items()}
    log("R1_RESUSAGE " + json.dumps(res_use))
    dbg = {a: torch.zeros(G * W, dtype=torch.int64, device=dev) for a in STAMPED}
    flush = torch.ones(64 * 1024, 1024, device=dev)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks_start": clk, "grid": G, "rounds": ROUNDS, "local": C.LOCAL, "tag": TAG, "r1_c1b_md5": md5,
           "utc_offset_s": time.localtime().tm_gmtoff, "flush": "read-only torch.sum 256 MB", "res_usage": res_use,
           "cases": {}, "ref_fail": [], "stamp_missing": []}
    cta = {}
    for bs in SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        d = arm_defs(mod, bs, sfx)
        arms = list(d)
        e = {a: mod._ext(d[a]) for a in arms}
        outs = {a: torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev) for a in arms}
        scr = {a: list(state["scratch"]) + ([dbg[a]] if a in dbg else []) for a in arms}
        fns = {a: (lambda a=a: e[a].okc_run(state["w"], scr[a], x, ids, tw, outs[a], state["lo"], state["cnt"], G)) for a in arms}
        graphs = {a: S.graph(fns[a]) for a in arms}
        st = {"bs": bs, "build_V1n": " ".join(d["V1n"]), "arms": arms}
        for a in arms:
            ok, msg = C.reference.check_implementation(data, outs[a], weights)
            st[f"{a}_ref_ok"] = bool(ok)
            if not ok:
                res["ref_fail"].append(f"bs{bs} {a}: {msg}")
                log(f"R1_REF_FAIL {a} bs{bs}: {msg}")
        st["V1r_bitident_V1n"] = bool(torch.equal(outs["V1r"], outs["V1n"]))   # info: same math, only the B owner moves
        hist = {a: torch.zeros((ROUNDS, G * W), dtype=torch.int64, device=dev) for a in arms if a in dbg}
        times = {a: [] for a in arms}
        win0 = time.time()
        for r in range(ROUNDS):
            for a in arms[r % len(arms):] + arms[:r % len(arms)]:
                if a in hist:
                    dbg[a].zero_()
                torch.sum(flush, dim=0, out=fsink)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                graphs[a].replay()
                e1.record()
                torch.cuda.synchronize()
                times[a].append(e0.elapsed_time(e1) * 1000.0)
                if a in hist:
                    hist[a][r].copy_(dbg[a])
        win1 = time.time()
        row = {"stats": st, "timed_window_epoch": [win0, win1], "clocks_after": B.env_info(),
               "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "iqr_us": {a: round(S.q(v, 2) - S.q(v, 0), 3) for a, v in times.items()}, "paired_diff_us": {}}
        for a_, b_ in (("V1r", "V1n"), ("V1s", "V1n"), ("V1rs", "V1r"), ("V1rs", "V1s")):
            dd = [p - q for p, q in zip(times[a_], times[b_])]
            row["paired_diff_us"][f"{a_}-{b_}"] = [round(statistics.median(dd), 3), round(S.q(dd, 0), 3), round(S.q(dd, 2), 3)]
        for a in hist:
            arr = hist[a].view(ROUNDS, G, W).cpu().numpy()
            cta[f"{a}_bs{bs}"] = R.cta_dump(arr)
            u = arr[:, :, 28] + arr[:, :, 29]
            row[f"{a}_units_max"] = int(u.max())
            row[f"{a}_units_min"] = int(u.min())
            row[f"{a}_units_sum"] = int(u[0].sum())
            per = [S.replay_metrics(h_, "c1b") for h_ in arr.tolist()]
            row[a] = S.summarize(per)
            row[a]["replays_with_stamps"] = sum(1 for p in per if p)
            if row[a]["replays_with_stamps"] < ROUNDS:
                res["stamp_missing"].append(f"bs{bs} {a}: {row[a]['replays_with_stamps']} / {ROUNDS}")
                log(f"R1_STAMP_MISSING {a} bs{bs}")
        res["cases"][f"bs{bs}"] = row
        log(f"R1_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "paired_diff_us")}
                                             | {k: v for k, v in row.items() if k.endswith(("_max", "_min", "_sum"))}))
        del graphs
        torch.cuda.empty_cache()
        res["elapsed_s"] = round(time.time() - R.T0, 1)
        json.dump(res, open(os.path.join(OUT, f"r1_{TAG}.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(OUT, f"r1_cta_{TAG}.npz"), t_slots=np.array(R.CTA_T), d_slots=np.array(R.CTA_D), **cta)
    bad = bool(res["ref_fail"] or res["stamp_missing"])
    log(f"R1_DONE {OUT} rc={1 if bad else 0}")
    return 1 if bad else 0


def decide():
    import numpy as np
    fs = sorted(glob.glob(os.path.join(OUT, "r1_h200_p[0-9].json")))
    if C.LOCAL or os.environ.get("R1_DECIDE_LOCAL"):
        fs = sorted(glob.glob(os.path.join(OUT, "r1_*.json")))
    rs = [json.load(open(f)) for f in fs]
    lines = [f"R1 decide over {len(rs)} process(es): {[os.path.basename(f) for f in fs]}"]
    R.OUT = OUT
    clk_ok, clk_msg = R.clock_check(rs) if rs else (False, "no runs")
    lines.append(f"CLOCK {'OK' if clk_ok else 'NOT STEADY / MISSING'}: {clk_msg}")
    ref = [x for r in rs for x in r["ref_fail"] if " V1r" in x]
    stm = [x for r in rs for x in r["stamp_missing"]]
    spill = []
    for r in rs:
        for bs in SHAPES:
            a, b = r["res_usage"].get(f"bs{bs}_V1r"), r["res_usage"].get(f"bs{bs}_V1n")
            if not a or not b or any(a.get(k, 0) > b.get(k, 0) for k in ("STACK", "LOCAL")):
                spill.append(f"bs{bs}: V1r {a} vs V1n {b}")
    pd = lambda r, bs: r["cases"].get(f"bs{bs}", {}).get("paired_diff_us", {}).get("V1r-V1n", [None])[0]  # noqa: E731
    units_bad = []
    for r in rs:
        for bs in SHAPES:
            c = r["cases"].get(f"bs{bs}")
            if not c:
                units_bad.append(f"bs{bs} missing")
                continue
            ideal = -(-c["V1rs_units_sum"] // r["grid"])
            if c["V1rs_units_max"] != ideal or c["V1s_units_sum"] != c["V1rs_units_sum"]:
                units_bad.append(f"bs{bs}: V1rs max {c['V1rs_units_max']} vs ceil {ideal} (sums {c['V1s_units_sum']} / {c['V1rs_units_sum']})")
            if bs == 16 and c["V1s_units_max"] != ideal + 1:
                units_bad.append(f"bs16: V1s max {c['V1s_units_max']} != ceil + 1 = {ideal + 1} (no coinciding round-up in this routing)")
    d16 = [pd(r, 16) for r in rs]
    d8 = [pd(r, 8) for r in rs]
    have = len(rs) >= 2 and all(v is not None for v in d16 + d8)
    go = have and all(v <= GO16 for v in d16) and all(v <= MAX8 for v in d8)
    stop = any(v is not None and v > STOP16 for v in d16) or any(v is not None and v > STOP8 for v in d8)
    v = "STOP" if stop else "GO" if go else "INCONCLUSIVE"
    if v == "GO" and (spill or not clk_ok):  # spill / clock: no-GO only (registered rule)
        v = "INVALID"
    if ref or stm or units_bad:  # bad data overrides every verdict, STOP included (Kimi review r1, 2026-10-29)
        v = "INVALID"
    lines.append(f"R1 {v} (rule: V1r-V1n <= {GO16} at bs16 AND <= +{MAX8} at bs8 in every process (>= 2) = GO; "
                 f"> {STOP16} at bs16 or > +{STOP8} at bs8 in any = STOP) bs16 {d16} bs8 {d8}"
                 + (f"; REF FAIL {ref}" if ref else "") + (f"; stamps {stm}" if stm else "")
                 + (f"; units {units_bad}" if units_bad else "") + (f"; res {spill}" if spill else ""))
    for r, f in zip(rs, fs):
        try:
            z = np.load(f.replace("/r1_", "/r1_cta_").replace(".json", ".npz"))
            k3, k5 = list(R.CTA_T).index(3), list(R.CTA_T).index(5)
            info = {}
            for bs in SHAPES:
                s_, r_ = z[f"V1s_bs{bs}"], z[f"V1rs_bs{bs}"]
                spread = lambda a: float(np.nanmedian(np.nanmax(a[:, :, k3], 1) - np.nanmedian(a[:, :, k3], 1)))  # noqa: E731
                end = lambda a: float(np.nanmedian(np.nanmax(a[:, :, k5], 1)))  # noqa: E731
                info[f"bs{bs}"] = {"Bdone_spread_V1s": round(spread(s_), 3), "Bdone_spread_V1rs": round(spread(r_), 3),
                                   "end_V1rs_minus_V1s": round(end(r_) - end(s_), 3)}
            lines.append(f"R1_INFO {r['tag']} " + json.dumps(info))
        except Exception as ex:  # info only
            lines.append(f"R1_INFO {r.get('tag')} unavailable: {ex}")
    for l in lines:
        print(l, flush=True)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "decide.txt"), "w").write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    if "--decide" in sys.argv:
        sys.exit(decide())
    if len(sys.argv) > 1 and sys.argv[1] == "arms":
        sys.exit(run_arms())
    print(__doc__)
    sys.exit(2)
