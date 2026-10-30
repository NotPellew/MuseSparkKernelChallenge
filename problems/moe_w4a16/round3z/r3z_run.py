#!/usr/bin/env python3
"""V1z smem-pad mechanism arm (round3z, 2026-10-30; combined plan item C2). Measurement only, no candidate, no okc.

Question: is V1z's gain (c1b dynamic smem 214,784 B -> 147,200 B, carveout 228 -> 164 KB, L1 28 -> 92 KB) from the L1/smem
carveout, or from something in the code? In this MoE harness V1z's DEVICE code is c1b's (OKC_SKSM is host-side only), so the
only thing V1z changes is the dynamic-smem request / carveout. The pad arms keep V1z's flag and raise only that request.

Arms per bs (8, 16), interleaved, rotating order every round, read-only 256 MB torch.sum flush before every CUDA-graph replay:
  V1n   c1b                                   dyn smem 214,784 (carveout 228)
  V1z   OKC_SKSM=1                            dyn smem 147,200 (carveout 164)
  V1zp  OKC_SKSM=1 OKC_SKPAD=1                V1n's request again (host falls through to the c1b return): carveout 228, L1 back
  V1zq  OKC_SKSM=1 OKC_SKPAD=180224           half-way (176 KiB + 1 KiB reserved > 164 -> carveout 196): dose-response point
  V1zc  OKC_SKSM=1 OKC_SKCARVE=100            V1z's request, carveout FORCED to max smem (L1 back to ~28 KB): the carveout test
                                              (KernelLab 30p F3: V1zp has V1n's code AND request, so it is an A/A, not a mechanism arm)
  V1s / V1zs / V1zps / V1zcs   the same with OKC_STP=1 (per-phase %globaltimer stamps; stamp arms are only compared with each other)
Pre-registered rule (written before any data): see README.md.
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "round2"))
import stp_run as S  # noqa: E402
import r2b_run as B  # noqa: E402
C = S.C

PROBE = os.path.join(HERE, "r3z_c1b.py")
ROUNDS = int(os.environ.get("R3Z_ROUNDS", "150" if not C.LOCAL else "6"))
SHAPES = [int(s) for s in os.environ.get("R3Z_SHAPES", "8,16").split(",")]
OUT = os.path.join(C.ROOT, "h200", "results", "round3z_pad") if not C.LOCAL else os.path.join(HERE, "results_local")
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['R3Z_PROC']}" if os.environ.get("R3Z_PROC") else "")
W = S.W
STAMPED = ("V1s", "V1zs", "V1zps", "V1zcs")
PAIRS = (("V1z", "V1n"), ("V1zp", "V1n"), ("V1zp", "V1z"), ("V1zq", "V1n"), ("V1zq", "V1z"), ("V1zs", "V1s"), ("V1zps", "V1s"),
         ("V1zps", "V1zs"), ("V1s", "V1n"), ("V1zc", "V1z"), ("V1zc", "V1n"), ("V1zcs", "V1zs"), ("V1zcs", "V1s"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def arm_defs(mod, M, sfx):
    b = C.base_defines(mod, M, sfx)
    assert "-DOKC_WGS=1" not in b and "-DOKC_SKSM=1" not in b, b
    z, p, qq, st, sf = ("-DOKC_SKSM=1",), ("-DOKC_SKSM=1", "-DOKC_SKPAD=1"), ("-DOKC_SKSM=1", "-DOKC_SKPAD=180224"), ("-DOKC_STP=1",), tuple(sfx)
    cv = ("-DOKC_SKSM=1", "-DOKC_SKCARVE=100")
    d = {"V1n": b + sf, "V1z": b + z + sf, "V1zp": b + p + sf, "V1zq": b + qq + sf, "V1zc": b + cv + sf,
         "V1s": b + st + sf, "V1zs": b + z + st + sf, "V1zps": b + p + st + sf, "V1zcs": b + cv + st + sf}
    if C.LOCAL:   # sm_120 has a 99 KB dynamic-smem cap and a 1-slot ring: the 176 KiB half-way pad cannot launch there
        del d["V1zq"]
    return d


def run():
    import numpy as np
    import torch
    mod = C.load(PROBE, "r3zp")
    dev = torch.device("cuda")
    clk = B.env_info()
    log(f"R3Z_START local={C.LOCAL} {clk} rounds={ROUNDS} shapes={SHAPES} r3z_c1b {C.md5(PROBE)[:8]}")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    if C.LOCAL:
        del full
        torch.cuda.empty_cache()
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    builds = []
    for M in SHAPES:
        for d in arm_defs(mod, M, sfx).values():
            if d not in builds:
                builds.append(d)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 if C.LOCAL else 4) as ex:
        list(ex.map(mod._ext, builds))
    res_use = {f"bs{M}_{a}": B.res_usage(mod._ext(d)) for M in SHAPES for a, d in arm_defs(mod, M, sfx).items()}
    smem = {f"bs{M}_{a}": int(mod._ext(d).okc_smem_q()) for M in SHAPES for a, d in arm_defs(mod, M, sfx).items()}
    log("R3Z_RESUSAGE " + json.dumps(res_use))
    log("R3Z_SMEM " + json.dumps(smem))
    dbg = {a: torch.zeros(G * W, dtype=torch.int64, device=dev) for a in STAMPED}
    flush = torch.ones(64 * 1024, 1024, device=dev)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks_start": clk, "grid": G, "rounds": ROUNDS, "local": C.LOCAL, "tag": TAG, "md5": C.md5(PROBE), "smem_bytes": smem,
           "res_usage": res_use, "cases": {}, "ref_fail": [], "stamp_missing": []}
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
        row = {"smem": {a: smem[f"bs{bs}_{a}"] for a in arms},
               "carve": {a: int(e[a].okc_carve_q()) for a in arms}}   # read back after the first launch set the attributes
        log(f"R3Z_CARVE bs{bs} " + json.dumps(row["carve"]))
        for a in arms:
            ok, msg = C.reference.check_implementation(data, outs[a], weights)
            row[f"{a}_ref_ok"] = bool(ok)
            if not ok:
                res["ref_fail"].append(f"bs{bs} {a}: {msg}")
                log(f"R3Z_REF_FAIL {a} bs{bs}: {msg}")
        hist = {a: torch.zeros((ROUNDS, G * W), dtype=torch.int64, device=dev) for a in STAMPED}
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
        row["timed_window_epoch"] = [win0, time.time()]
        row["clocks_after"] = B.env_info()
        row["median_us"] = {a: round(statistics.median(v), 3) for a, v in times.items()}
        row["iqr_us"] = {a: round(S.q(v, 2) - S.q(v, 0), 3) for a, v in times.items()}
        row["paired_diff_us"] = {}
        for a_, b_ in PAIRS:
            if a_ not in times or b_ not in times:
                continue
            dd = [p - q for p, q in zip(times[a_], times[b_])]
            row["paired_diff_us"][f"{a_}-{b_}"] = [round(statistics.median(dd), 3), round(S.q(dd, 0), 3), round(S.q(dd, 2), 3)]
        for a in STAMPED:   # per-phase table: median over replays of each CTA-median phase time (us from the replay start)
            arr = hist[a].cpu().numpy().reshape(ROUNDS, G, W)
            per = [S.replay_metrics(arr[r_].tolist(), "c1b") for r_ in range(ROUNDS)]
            row[a] = S.summarize(per)
            n = sum(1 for p in per if p)
            if n < ROUNDS:
                res["stamp_missing"].append(f"bs{bs} {a}: {n} / {ROUNDS}")
        res["cases"][f"bs{bs}"] = row
        log(f"R3Z_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "paired_diff_us", "clocks_after")}))
        del graphs
        torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(OUT, f"r3z_{TAG}.json"), "w"), indent=1)
    bad = bool(res["ref_fail"] or res["stamp_missing"])
    log(f"R3Z_DONE {OUT} rc={1 if bad else 0}")
    return 1 if bad else 0


PH = ("routed", "first_a", "a_done", "first_b", "last_b", "b_done", "pass", "exit", "exit_max", "barrier", "final_exit", "spin_sum", "b_end_spread")
# decision rule constants (README, revised 2026-10-30 19:4x CET before any box data, KernelLab 30p F1-F3):
# gain = V1n - V1z (us); A/A = V1zp - V1n (same device code AND request: must be ~0); cfrac = (V1zc - V1z) / gain
GAIN_MIN, AA_MAX, F_L1, F_NOTL1 = 0.30, 0.25, 0.70, 0.30
H200_SMEM = {"V1n": 214784, "V1z": 147200, "V1zp": 214784, "V1zq": 180224, "V1zc": 147200,
             "V1s": 214784, "V1zs": 147200, "V1zps": 214784, "V1zcs": 147200}


def pattern_errors(r):
    """F2: the request / carveout pattern must be what the arms claim, else the run says nothing"""
    errs = []
    for bs, row in r["cases"].items():
        sm, cv = row.get("smem", {}), row.get("carve", {})
        rel = [("V1zp", "==", "V1n"), ("V1zps", "==", "V1n"), ("V1s", "==", "V1n"), ("V1zs", "==", "V1z"), ("V1zc", "==", "V1z"),
               ("V1zcs", "==", "V1z"), ("V1z", "<", "V1n")] + ([("V1z", "<", "V1zq"), ("V1zq", "<", "V1n")] if "V1zq" in sm else [])
        for a, op, b_ in rel:
            if a in sm and b_ in sm and not (sm[a] == sm[b_] if op == "==" else sm[a] < sm[b_]):
                errs.append(f"{bs} smem {a}={sm[a]} not {op} {b_}={sm[b_]}")
        if not r.get("local"):
            errs += [f"{bs} smem {a}={sm.get(a)} != {v}" for a, v in H200_SMEM.items() if sm.get(a) != v]
        for a, v in cv.items():
            want = 100 if a in ("V1zc", "V1zcs") else -1
            if v != want:
                errs.append(f"{bs} carve {a}={v} != {want}")
        if not cv:
            errs.append(f"{bs} carve read-back missing")
    return errs


def decide(files=None):
    """pooled over the process files: per bs, paired medians; per-bs class; overall class needs both bs to agree"""
    import glob
    fs = files or sorted(glob.glob(os.path.join(OUT, "r3z_h200_p[0-9].json")) or glob.glob(os.path.join(OUT, "r3z_*.json")))
    rs = [json.load(open(f)) for f in fs]
    if not rs:
        print("R3Z_DECIDE: no data")
        return 2
    invalid = [x for r in rs for x in r.get("ref_fail", []) + [f"stamps {s}" for s in r.get("stamp_missing", [])] + pattern_errors(r)]
    cls = {}
    for bs in rs[0]["cases"]:
        pd = [r["cases"][bs]["paired_diff_us"] for r in rs if bs in r["cases"]]
        m = lambda k: [p[k][0] if k in p else None for p in pd]   # noqa: E731  per-process paired medians
        z_n, zp_n, zc_z, zc_n = m("V1z-V1n"), m("V1zp-V1n"), m("V1zc-V1z"), m("V1zc-V1n")
        gain = [-v for v in z_n]
        cfrac = [(c / g if g > 0 else None) if c is not None else None for c, g in zip(zc_z, gain)]
        print(f"R3Z_{bs}: gain(V1n-V1z) per proc {gain}; A/A V1zp-V1n (same code + request, must be ~0) {zp_n}; "
              f"V1zc-V1z (forced carveout 100) {zc_z}; V1zc-V1n {zc_n}; cfrac {cfrac}; V1zq-V1z (dose) {m('V1zq-V1z')}")
        if any(v is None or abs(v) > AA_MAX for v in zp_n):
            cls[bs] = "INVALID (A/A V1zp vs V1n beyond +-%.2f us)" % AA_MAX
        elif any(g < GAIN_MIN for g in gain):
            cls[bs] = "NO-GAIN (the request-size gain V1n-V1z < %.2f us in some process: mechanism question moot at this bs)" % GAIN_MIN
        elif any(f is None for f in cfrac):
            cls[bs] = "REQUEST-SIZE GAIN REPLICATES; mechanism UNKNOWN (no V1zc data)"
        elif all(f >= F_L1 for f in cfrac):
            cls[bs] = "REQUEST-SIZE GAIN REPLICATES; CARVEOUT (forcing V1n's carveout, L1 ~28 KB, at V1z's request removes it)"
        elif all(f <= F_NOTL1 for f in cfrac):
            cls[bs] = "REQUEST-SIZE GAIN REPLICATES; NOT-CARVEOUT (it survives V1n's carveout: the request size itself, OR the carveout hint was ignored; PDL is off here, so UNEXPLAINED: read the stamps)"
        else:
            cls[bs] = "REQUEST-SIZE GAIN REPLICATES; MECHANISM MIXED"
        print(f"R3Z_{bs}_CLASS {cls[bs]}")
    print("R3Z_STAMPS (median us per phase; V1s / V1zs / V1zps / V1zcs)")
    for bs in rs[0]["cases"]:
        for ph in PH:
            vals = {a: [r["cases"][bs][a].get(ph) for r in rs] for a in STAMPED}
            print(f"  {bs} {ph:12s} " + "  ".join(f"{a}={v}" for a, v in vals.items()))
    allc = set(cls.values())
    overall = (next(iter(allc)) if len(allc) == 1 else "MIXED/DISAGREE " + json.dumps(cls)) if not invalid else "INVALID " + json.dumps(invalid)
    print("R3Z_VERDICT " + overall)
    return 0


if __name__ == "__main__":
    if "--decide" in sys.argv:
        sys.exit(decide())
    if len(sys.argv) > 1 and sys.argv[1] == "arms":
        sys.exit(run())
    print(__doc__)
    sys.exit(2)
