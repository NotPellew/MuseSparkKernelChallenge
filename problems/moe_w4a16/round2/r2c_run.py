#!/usr/bin/env python3
"""MoE round 2c (Opus #1, 2026-10-29): the H-HMIO falsifier (design_opus1.md 6.3 + KernelLab 29zt), measurement only.
READ-ONLY 256 MB flush (torch.sum) before every timed CUDA-graph replay, rotating arm order, the judge's case seeds, bs 1 /
8 / 16; outputs under h200/results/round2c_opus1/. Reuses r2b_run.py's timing / res-usage helpers.

  mio   mio_c1b.py (make_mio.py) arms, 2 processes x 120 rounds (jobs_r2c.sh):
          V1n  device code = c1b                              V1h  helper-lite (replication of round 2b's cut)
          V1m  OKC_HMIO=16: + 16 independent LDS.128 per unit on the WS helper (MIO only)
          V1f  OKC_HFMA=48: a dependent FFMA chain per unit on the helper (matched-latency NON-MIO control, ~192 cycles)
        V1m / V1f record the helper's cycles inside the injected block (median CTA, cycles per unit) to check the match;
        every arm's ptxas registers / stack / local are logged (cuobjdump -res-usage of the built module).
  --decide  H_HMIO PASS / FAIL / INCONCLUSIVE (pre-registered 2026-10-29 ~19:35Z, orchestrator + KernelLab 29zt, before data):
          PASS  (V1m - V1f) >= +1.0 us at bs16 AND >= +0.33 us at bs8 (29 / 87 units) in every process (>= 2), AND the ncu
                stall imbalance at bs16 >= 1.2 = max over {mio_throttle, short_scoreboard} of
                (smsp__warps_issue_stalled_<r> max / avg) / (sm__inst_executed max / avg)   (intra-SM, as round 2b's (a)),
                AND V1m / V1f do not spill more than V1n;
          FAIL  (V1m - V1f) < +0.5 us at bs16 in every process: the helper's MIO ops are not the lever, K1 / K1L stay closed;
          INCONCLUSIVE otherwise (incl. missing data). The injected-cycle match is reported (not gated).

  box:   R2C_PROC=k python3 -u problems/moe_w4a16/round2/r2c_run.py mio
  local: OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python problems/moe_w4a16/round2/r2c_run.py mio --local
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2b_run as B  # noqa: E402  (stp_run / fp_common env + loader, timed_rounds, paired, res_usage, env_info)
S, C = B.S, B.C
import torch  # noqa: E402

MIO = os.path.join(HERE, "mio_c1b.py")
ROUNDS = int(os.environ.get("R2C_ROUNDS", "120" if not C.LOCAL else "6"))
OUT = os.path.join(C.ROOT, "h200", "results", "round2c_opus1") if not C.LOCAL else os.path.join(HERE, "results_local")
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['R2C_PROC']}" if os.environ.get("R2C_PROC") else "")
NMIO, NFMA = 16, 48   # NFMA calibrated: 48 dependent FFMAs ~ 192 cycles ~ the HMIO block measured locally (189-192)
PASS16, PASS8, FAIL16, STALL_GATE = 1.0, 0.33, 0.5, 1.2
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def run_mio():
    clk = B.env_info()
    log(f"R2C_MIO_START local={C.LOCAL} {clk} rounds={ROUNDS} mio_c1b {C.md5(MIO)[:8]}")
    B.ROUNDS = ROUNDS
    mod = C.load(MIO, "r2m")
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    shapes = [int(s) for s in os.environ.get("R2C_SHAPES", "1,8,16").split(",")]

    def defs(M):
        b = C.base_defines(mod, M, sfx)
        assert "-DOKC_WGS=1" not in b
        return {"V1n": b + tuple(sfx), "V1m": b + (f"-DOKC_HMIO={NMIO}",) + tuple(sfx),
                "V1f": b + (f"-DOKC_HFMA={NFMA}",) + tuple(sfx), "V1h": b + ("-DOKC_HLITE=1",) + tuple(sfx)}
    builds = []
    for M in shapes:
        for d in defs(M).values():
            if d not in builds:
                builds.append(d)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(mod._ext, builds))
    res_use = {f"bs{M}_{a}": B.res_usage(mod._ext(d)) for M in shapes for a, d in defs(M).items()}
    log(f"R2C_MIO_BUILT {len(builds)} builds grid={G} sfx={sfx}")
    log("R2C_MIO_RESUSAGE " + json.dumps(res_use))
    scr_h = mod._make_scratch(dev)          # helper-lite writes garbage: its own scratch
    W = S.W
    dbg = {a: torch.zeros(G * W, dtype=torch.int64, device=dev) for a in ("V1m", "V1f")}
    flush = torch.ones(64 * 1024, 1024, device=dev)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks_start": clk, "grid": G, "rounds": ROUNDS, "mio_c1b_md5": C.md5(MIO), "flush": "read-only torch.sum 256 MB",
           "n_mio": NMIO, "n_fma": NFMA, "res_usage": res_use, "cases": {}}
    arms = ["V1n", "V1m", "V1f", "V1h"]
    for bs in shapes:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        d = defs(bs)
        e = {a: mod._ext(d[a]) for a in arms}
        outs = {a: torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev) for a in arms}
        scr = {"V1n": list(state["scratch"]), "V1m": list(state["scratch"]) + [dbg["V1m"]],
               "V1f": list(state["scratch"]) + [dbg["V1f"]], "V1h": list(scr_h)}
        fns = {a: (lambda a=a: e[a].okc_run(state["w"], scr[a], x, ids, tw, outs[a], state["lo"], state["cnt"], G)) for a in arms}
        graphs = {a: S.graph(fns[a]) for a in arms}
        st = {"bs": bs, "build": " ".join(d["V1n"])}
        for a in ("V1n", "V1m", "V1f"):
            ok, msg = C.reference.check_implementation(data, outs[a], weights)
            st[f"{a}_ref_ok"] = bool(ok)
            if not ok:
                log(f"R2C_REF_FAIL {a} bs{bs}: {msg}")
        times = B.timed_rounds(arms, graphs, flush, fsink)
        inj = {}
        for a in dbg:  # the last replay's per-CTA cycles inside the injected block, per unit
            h = dbg[a].view(G, W).cpu().tolist()
            per = [r[21] / r[22] for r in h if r[22] > 0]
            inj[a] = round(statistics.median(per), 1) if per else None
        row = {"stats": st, "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "paired_diff_us": {"V1m-V1n": B.paired(times, "V1m", "V1n"), "V1f-V1n": B.paired(times, "V1f", "V1n"),
                                  "V1m-V1f": B.paired(times, "V1m", "V1f"), "V1h-V1n": B.paired(times, "V1h", "V1n")},
               "inject_cycles_per_unit": inj, "clocks_end": B.env_info()}
        res["cases"][f"bs{bs}"] = row
        log(f"R2C_MIO_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "paired_diff_us", "inject_cycles_per_unit", "clocks_end")}))
        del graphs
        torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(OUT, f"mio_{TAG}.json"), "w"), indent=1)
    print("\n| bs | V1n | V1m - V1n (HMIO) | V1f - V1n (FMA control) | V1m - V1f (gated) | V1h - V1n (lite) | cycles / unit HMIO, FMA |", flush=True)
    print("|---|---|---|---|---|---|---|", flush=True)
    for k, r in res["cases"].items():
        p = r["paired_diff_us"]
        print(f"| {k} | {r['median_us']['V1n']} | {p['V1m-V1n']} | {p['V1f-V1n']} | {p['V1m-V1f']} | {p['V1h-V1n']} | "
              f"{r['inject_cycles_per_unit'].get('V1m')}, {r['inject_cycles_per_unit'].get('V1f')} |", flush=True)
    print("R2C_MIO_RESUSAGE " + json.dumps(res_use), flush=True)
    log(f"R2C_MIO_DONE {OUT}")


def decide():
    import glob
    fs = sorted(glob.glob(os.path.join(OUT, "mio_h200_p[0-9].json")))
    rs = [json.load(open(f)) for f in fs]
    ncu_f = os.path.join(OUT, "ncu2_summary.json")
    ncu = json.load(open(ncu_f)) if os.path.exists(ncu_f) else None
    why, missing = [], []
    if len(rs) < 2:
        missing.append(f"mio processes {len(rs)} < 2")

    def pdv(r, bs):
        v = r["cases"].get(f"bs{bs}", {}).get("paired_diff_us", {}).get("V1m-V1f")
        return None if v is None else v[0]
    d = {b: [pdv(r, b) for r in rs] for b in (8, 16)}
    if any(v is None for b in (8, 16) for v in d[b]):
        missing.append("a V1m - V1f value is missing")
    t_ok = len(rs) >= 2 and all(v is not None and v >= PASS16 for v in d[16]) and all(v is not None and v >= PASS8 for v in d[8])
    t_fail = len(rs) >= 2 and all(v is not None and v < FAIL16 for v in d[16])
    why.append(f"V1m-V1f bs16 {d[16]} (PASS >= +{PASS16}, FAIL < +{FAIL16}), bs8 {d[8]} (PASS >= +{PASS8}): timing {t_ok}")
    spill = []
    for r in rs:
        ru = r.get("res_usage") or {}
        for b in (8, 16):
            base = ru.get(f"bs{b}_V1n")
            for a in ("V1m", "V1f"):
                x = ru.get(f"bs{b}_{a}")
                if not base or not x:
                    spill.append(f"bs{b} {a} res_usage missing")
                elif x.get("LOCAL", 0) > base.get("LOCAL", 0) or x.get("STACK", 0) > base.get("STACK", 0):
                    spill.append(f"bs{b} {a} spills ({base} vs {x})")
    spill = sorted(set(spill))
    spill_bad = any("spills" in s for s in spill)
    if spill:
        why.append(("INVALID: " if spill_bad else "note: ") + "; ".join(spill))
    why.append("info: injected cycles / unit (HMIO, FMA) " + json.dumps(
        {f"bs{b}": [[r['cases'].get(f'bs{b}', {}).get('inject_cycles_per_unit', {}).get(a) for a in ('V1m', 'V1f')] for r in rs] for b in (8, 16)}))
    why.append("info: lite replication V1h-V1n " + json.dumps(
        {f"bs{b}": [r['cases'].get(f'bs{b}', {}).get('paired_diff_us', {}).get('V1h-V1n') for r in rs] for b in (8, 16)}))
    s_ok = False
    if ncu and "bs16" in ncu:
        st = {k: ncu["bs16"].get(k) for k in ("mio_throttle_intra", "short_scoreboard_intra")}
        vals = [v for v in st.values() if v is not None]
        s_ok = bool(vals) and max(vals) >= STALL_GATE
        if not vals:
            missing.append("ncu stall ratios missing")
        why.append(f"ncu bs16 stall imbalance (intra-SM) {json.dumps(st)} (need max >= {STALL_GATE}): {s_ok}; info "
                   + json.dumps({b: ncu.get(b) for b in ("bs8", "bs16")}))
    else:
        missing.append("ncu2 summary missing")
    if t_fail:
        verdict = "FAIL"
    elif t_ok and s_ok and not spill_bad and not missing:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    if missing:
        why.append("missing: " + "; ".join(missing))
    line = f"H_HMIO {verdict} (" + "; ".join(why) + ")"
    print(line, flush=True)
    open(os.path.join(OUT, "h_hmio.txt"), "w").write(line + "\n")
    return 0


if __name__ == "__main__":
    if "--decide" in sys.argv:
        sys.exit(decide())
    run_mio()
