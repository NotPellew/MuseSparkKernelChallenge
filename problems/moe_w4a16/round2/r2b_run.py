#!/usr/bin/env python3
"""MoE round 2b (Opus #1, 2026-10-29): two measurement-only probes, READ-ONLY 256 MB flush (torch.sum) before every timed
CUDA-graph replay, rotating arm order, the judge's case seeds; outputs under h200/results/round2b_opus1/.

  hl   K1L falsifier, timing part (design_opus1.md 5.6-5.7): bs 1 / 8 / 16, hl_c1b.py (make_hl.py) arms
         V1n  OKC_HLITE=0 (device code = c1b)         V1h  OKC_HLITE=1 (the WS helper without its arithmetic)
         V1s  V1n + OKC_STP=1 (write-only stamps)     V1hs V1h + OKC_STP=1
         V1hh OKC_HHEAVY=12 (+~240 helper issue slots per unit; ON by default, R2B_HEAVY=0 drops it)
       paired V1hh - V1n and V1h - V1n, the stamp spans V1hs vs V1s, and every arm's ptxas registers / stack / local
       (cuobjdump -res-usage of the built module). V1h output is wrong by design (not checked).
  wgs  rider: the feed probe's structure split with a read-only flush at the WGS shapes bs 32 / 128 / 256 (the 0637
       absolutes there are write-flush only, KernelLab 29zj / 29zo): V1 = c1b kernel_fn, V2 / V2f = fp_c1b.py (KernelLab,
       committed, md5-asserted) no-math / no-math + no final, V3 = fp_stream.py's pure stream of c1b's traced units.
  --decide  K1L_FALSIFIER PASS / FAIL / INCONCLUSIVE under the rule re-registered ~18:35Z and amended ~18:45Z (KernelLab
       29zp: (a) on the INTRA-SM excess), see decide(). Flags ncu durations > 15 % off the event timing.

  box:   python3 -u problems/moe_w4a16/round2/r2b_run.py hl|wgs     (R2B_PROC=k tags the outputs _p<k>)
  local: OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python problems/moe_w4a16/round2/r2b_run.py hl --local
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stp_run as S  # noqa: E402  (fp_common env + loader, graph(), replay_metrics(), summarize(), q())
C = S.C
import torch  # noqa: E402

HL = os.path.join(HERE, "hl_c1b.py")
ROUNDS = int(os.environ.get("R2B_ROUNDS", "120" if not C.LOCAL else "6"))
OUT = os.path.join(C.ROOT, "h200", "results", "round2b_opus1") if not C.LOCAL else os.path.join(HERE, "results_local")
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['R2B_PROC']}" if os.environ.get("R2B_PROC") else "")
# K1L rule, re-registered 2026-10-29 ~18:35Z (orchestrator) BEFORE any data; bs8 values = bs16 x 29 / 87 units per CTA
ISSUE_GATE, NCU_XCHECK = 1.08, 0.15
HEAVY_ADD = {16: 4.5, 8: 1.5}      # (b) helper-heavy must ADD >= this (us)
LITE_CUT = {16: 1.0, 8: 0.35}      # (c) helper-lite must CUT >= this (us)
HEAVY_FAIL_BS16 = 1.5              # heavy adds < 1.5 us at bs16 in every process -> the helper is off the critical path -> FAIL
FPC_MD5, FPS_MD5 = "75e58aafedac68aff3890c005bc5d53e", "97e6ea4a127e89e049fd6b94cc3e2285"   # committed fp_c1b / fp_stream
HEAVY = os.environ.get("R2B_HEAVY", "1") == "1"   # optional arm V1hh = OKC_HHEAVY=12 (+~240 helper issue slots per unit); off by default
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def timed_rounds(arms, graphs, flush, fsink, dbg=None, hist=None):
    times = {a: [] for a in arms}
    for r in range(ROUNDS):
        for a in arms[r % len(arms):] + arms[:r % len(arms)]:
            if dbg and a in dbg:
                dbg[a].zero_()
            torch.sum(flush, dim=0, out=fsink)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            graphs[a].replay()
            e1.record()
            torch.cuda.synchronize()
            times[a].append(e0.elapsed_time(e1) * 1000.0)
            if dbg and a in dbg:
                hist[a][r].copy_(dbg[a])
    return times


def paired(times, a, b):
    d = [x - y for x, y in zip(times[a], times[b])]
    return [round(statistics.median(d), 3), round(S.q(d, 0), 3), round(S.q(d, 2), 3)]


def res_usage(ext):
    """ptxas resources of moe_fused<false> in a built module: cuobjdump -res-usage on its .so (None if unavailable)"""
    import re
    import shutil
    import subprocess
    cu = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")
    try:
        txt = subprocess.run([cu, "-res-usage", ext.__file__], capture_output=True, text=True, timeout=120).stdout
    except Exception:  # noqa: BLE001
        return None
    lines = txt.splitlines()
    for i, l in enumerate(lines):
        if "moe_fusedILb0" in l and i + 1 < len(lines):
            m = {k: int(v) for k, v in re.findall(r"(REG|STACK|LOCAL):(\d+)", lines[i + 1])}
            return m or None
    return None


def env_info():
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        return f"n/a ({ex})"


def run_hl():
    clk = env_info()
    log(f"R2B_HL_START local={C.LOCAL} {clk} rounds={ROUNDS} hl_c1b {C.md5(HL)[:8]}")
    mod = C.load(HL, "r2h")
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    shapes = [int(s) for s in os.environ.get("R2B_SHAPES", "1,8,16").split(",")]

    def defs(M):
        b = C.base_defines(mod, M, sfx)
        assert "-DOKC_WGS=1" not in b
        hl, st = ("-DOKC_HLITE=1",), ("-DOKC_STP=1",)
        d = {"V1n": b + tuple(sfx), "V1h": b + hl + tuple(sfx), "V1s": b + st + tuple(sfx), "V1hs": b + hl + st + tuple(sfx)}
        if HEAVY:
            d["V1hh"] = b + ("-DOKC_HHEAVY=12",) + tuple(sfx)
        return d
    builds = []
    for M in shapes:
        for d in defs(M).values():
            if d not in builds:
                builds.append(d)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(mod._ext, builds))
    log(f"R2B_HL_BUILT {len(builds)} builds grid={G} sfx={sfx}")
    res_use = {}
    for M in shapes:
        for a_, d_ in defs(M).items():
            res_use[f"bs{M}_{a_}"] = res_usage(mod._ext(d_))
    log("R2B_HL_RESUSAGE " + json.dumps(res_use))
    scr_h = mod._make_scratch(dev)          # the helper-lite arms write garbage: their own scratch
    W = S.W
    dbg = {a: torch.zeros(G * W, dtype=torch.int64, device=dev) for a in ("V1s", "V1hs")}
    flush = torch.ones(64 * 1024, 1024, device=dev)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks": clk, "grid": G, "rounds": ROUNDS, "hl_c1b_md5": C.md5(HL), "flush": "read-only torch.sum 256 MB", "cases": {},
           "res_usage": res_use}
    arms = ["V1n", "V1h", "V1s", "V1hs"] + (["V1hh"] if HEAVY else [])
    res["heavy_arm"] = HEAVY
    for bs in shapes:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        d = defs(bs)
        e = {a: mod._ext(d[a]) for a in arms}
        outs = {a: torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev) for a in arms}
        scr = {"V1n": list(state["scratch"]), "V1s": list(state["scratch"]) + [dbg["V1s"]],
               "V1h": list(scr_h), "V1hs": list(scr_h) + [dbg["V1hs"]], "V1hh": list(state["scratch"])}
        fns = {a: (lambda a=a: e[a].okc_run(state["w"], scr[a], x, ids, tw, outs[a], state["lo"], state["cnt"], G)) for a in arms}
        graphs = {a: S.graph(fns[a]) for a in arms}
        st = {"bs": bs, "build": " ".join(d["V1n"])}
        for a in ("V1n", "V1s") + (("V1hh",) if HEAVY else ()):
            ok, msg = C.reference.check_implementation(data, outs[a], weights)
            st[f"{a}_ref_ok"] = bool(ok)
            if not ok:
                log(f"R2B_REF_FAIL {a} bs{bs}: {msg}")
        hist = {a: torch.zeros((ROUNDS, G * W), dtype=torch.int64, device=dev) for a in dbg}
        times = timed_rounds(arms, graphs, flush, fsink, dbg, hist)
        row = {"stats": st, "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "paired_diff_us": {"V1h-V1n": paired(times, "V1h", "V1n"), "V1hs-V1s": paired(times, "V1hs", "V1s"),
                                  "V1s-V1n": paired(times, "V1s", "V1n")}}
        if HEAVY:
            row["paired_diff_us"]["V1hh-V1n"] = paired(times, "V1hh", "V1n")
        for a in dbg:
            h = hist[a].view(ROUNDS, G, W).cpu().tolist()
            per = [S.replay_metrics(h[r], "c1b") for r in range(ROUNDS)]
            sm = S.summarize(per)
            row[a] = {k: sm.get(k) for k in ("a_span", "b_span", "mw_a", "mw_b", "a_stream_bound", "b_stream_bound",
                                             "a_tail", "b_tail", "credit_lag", "a_exposed", "spin_sum", "a_done", "exit_max")}
        row["span_diff_us"] = {k: (None if row["V1hs"][k] is None or row["V1s"][k] is None else round(row["V1hs"][k] - row["V1s"][k], 3))
                               for k in ("a_span", "b_span", "a_tail", "credit_lag", "a_done", "exit_max")}
        res["cases"][f"bs{bs}"] = row
        log(f"R2B_HL_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "paired_diff_us", "span_diff_us")}))
        del graphs
        torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(OUT, f"hl_{TAG}.json"), "w"), indent=1)
    print("\n| bs | V1n | V1h - V1n (helper-lite) | V1s - V1n (stamps) | A span: V1s -> V1hs | B span | credit lag | weight-wait A frac: V1s -> V1hs |", flush=True)
    print("|---|---|---|---|---|---|---|---|", flush=True)
    for k, r in res["cases"].items():
        print(f"| {k} | {r['median_us']['V1n']} | {r['paired_diff_us']['V1h-V1n']} | {r['paired_diff_us']['V1s-V1n'][0]} | "
              f"{r['V1s']['a_span']} -> {r['V1hs']['a_span']} | {r['V1s']['b_span']} -> {r['V1hs']['b_span']} | "
              f"{r['V1s']['credit_lag']} -> {r['V1hs']['credit_lag']} | {r['V1s']['a_stream_bound']} -> {r['V1hs']['a_stream_bound']} |", flush=True)
    print("R2B_HL_RESUSAGE " + json.dumps(res_use), flush=True)
    log(f"R2B_HL_DONE {OUT}")


def run_wgs():
    import fp_stream
    clk = env_info()
    log(f"R2B_WGS_START local={C.LOCAL} {clk} rounds={ROUNDS}")
    assert C.md5(C.FPC) == FPC_MD5 and C.md5(fp_stream.__file__) == FPS_MD5, "fp_c1b.py / fp_stream.py are not the committed files"
    c1b, fp = C.load_mods()
    dev = torch.device("cuda")
    weights = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    state = c1b.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    shapes = [int(s) for s in os.environ.get("R2B_SHAPES", "32,128,256").split(",")]
    builds = []
    for M in shapes:
        for d in (C.trace_defines(fp, M, sfx), C.v2_defines(fp, M, sfx), C.v2f_defines(fp, M, sfx)):
            if d not in builds:
                builds.append(d)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(fp._ext, builds))
    sx = fp_stream.ext()
    log(f"R2B_WGS_BUILT {len(builds)} fp builds + stream grid={G} sfx={sfx}")
    ns = c1b.MAIN_NS
    scratch2 = c1b._make_scratch(dev)
    dbg_t = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    flush = torch.ones(64 * 1024, 1024, device=dev)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks": clk, "grid": G, "rounds": ROUNDS, "fp_c1b_md5": C.md5(C.FPC), "fp_stream_md5": C.md5(fp_stream.__file__),
           "flush": "read-only torch.sum 256 MB", "cases": {}}
    arms = ["V1", "V2", "V2f", "V3"]
    for bs in shapes:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        bdef = C.base_defines(fp, bs, sfx)
        l2h = 0 if "-DOKC_L2H=0" in bdef else 1
        et = fp._ext(C.trace_defines(fp, bs, sfx))
        dbg_t.zero_()
        out_t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        et.okc_run(state["w"], list(state["scratch"]) + [dbg_t], x, ids, tw, out_t, state["lo"], state["cnt"], G)
        torch.cuda.synchronize()
        cnt = dbg_t[:G].cpu().tolist()
        assert max(cnt) <= C.FPT_CAP
        tab = dbg_t[G:].view(G, C.FPT_CAP).cpu()
        lists = [tab[b, :cnt[b]].tolist() for b in range(G)]
        ok_t, _ = C.reference.check_implementation(data, out_t, weights)
        t3, s3 = fp_stream.table(lists, dev)
        e2, e2f = fp._ext(C.v2_defines(fp, bs, sfx)), fp._ext(C.v2f_defines(fp, bs, sfx))
        out2 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
        fns = {"V1": lambda: c1b.kernel_fn(data, state),
               "V2": lambda: e2.okc_run(state["w"], scratch2, x, ids, tw, out2, state["lo"], state["cnt"], G),
               "V2f": lambda: e2f.okc_run(state["w"], scratch2, x, ids, tw, out2, state["lo"], state["cnt"], G),
               "V3": lambda: sx.fp_stream_run(t3, s3, sink, G, ns, l2h)}
        graphs = {a: S.graph(fns[a]) for a in arms}
        ok1, _ = C.reference.check_implementation(data, c1b.kernel_fn(data, state), weights)
        times = timed_rounds(arms, graphs, flush, fsink)
        nbytes = sum(map(len, lists)) * fp_stream.UNIT_BYTES
        row = {"stats": {"bs": bs, "units": sum(map(len, lists)), "bytes_MB": round(nbytes / 1e6, 2), "trace_ref_ok": bool(ok_t),
                         "v1_ref_ok": bool(ok1)},
               "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "TBps": {a: round(nbytes / (statistics.median(v) * 1e-6) / 1e12, 3) for a, v in times.items()},
               "paired_diff_us": {"V1-V2 math": paired(times, "V1", "V2"), "V2-V2f final": paired(times, "V2", "V2f"),
                                  "V2f-V3 structure": paired(times, "V2f", "V3"), "V1-V3 total": paired(times, "V1", "V3")}}
        res["cases"][f"bs{bs}"] = row
        log(f"R2B_WGS_CASE bs{bs}: " + json.dumps(row))
        del graphs
        torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(OUT, f"wgs_{TAG}.json"), "w"), indent=1)
    print("\n| bs | MB | V1 | V2 | V2f | V3 | V1-V2 math | V2-V2f final | V2f-V3 structure | V3 TB/s |", flush=True)
    print("|---|---|---|---|---|---|---|---|---|---|", flush=True)
    for k, r in res["cases"].items():
        m, p = r["median_us"], r["paired_diff_us"]
        print(f"| {k} | {r['stats']['bytes_MB']} | {m['V1']} | {m['V2']} | {m['V2f']} | {m['V3']} | {p['V1-V2 math'][0]} | "
              f"{p['V2-V2f final'][0]} | {p['V2f-V3 structure'][0]} | {r['TBps']['V3']} |", flush=True)
    log(f"R2B_WGS_DONE {OUT}")


def decide():
    """K1L falsifier, re-registered 2026-10-29 ~18:35Z (orchestrator; KernelLab reviews it with the batch) BEFORE any data.
    AMENDED ~18:45Z (KernelLab 29zp, still before any data): (a) gates on the INTRA-SM excess, because the smsp max / avg
    rollups are GPU-wide (528 sub-partitions) and an inter-SM imbalance would pass them; (b) needs V1hh's ptxas stack /
    local no larger than V1n's (a spill-driven slowdown must not pass); (c) also prints whether its IQR excludes 0.
    Per process k (>= 2 hl processes):
      (a) ncu INTRA-SM excess = (smsp__issue_active max / avg) / (sm__inst_executed max / avg) >= 1.08 at bs8 AND bs16
          (one ncu run; the raw smsp ratios, the SM-level ratios and warps per sub-partition are reported alongside);
      (b) helper-heavy ADDS: V1hh - V1n >= +4.5 us at bs16 and >= +1.5 us at bs8;
      (c) helper-lite CUTS: V1h - V1n <= -1.0 us at bs16 and <= -0.35 us at bs8.
    PASS = (a) and (b) and (c) in every process.
    FAIL = (a) fails, or V1hh - V1n < +1.5 us at bs16 in every process (the helper is off the critical path): K1 / K1L close.
    INCONCLUSIVE = anything else (no build; report), including missing data.
    Also flags ncu kernel durations > 15 % off the hl job's event-timed V1n medians (KernelLab 29zo; not gated)."""
    import glob
    fs = sorted(glob.glob(os.path.join(OUT, "hl_h200_p[0-9].json")))
    hl = [json.load(open(f)) for f in fs]
    ncu_f = os.path.join(OUT, "ncu_summary.json")
    ncu = json.load(open(ncu_f)) if os.path.exists(ncu_f) else None
    why, missing = [], []

    def pdv(r, bs, key):
        v = r["cases"].get(f"bs{bs}", {}).get("paired_diff_us", {}).get(key)
        return None if v is None else v[0]
    if len(hl) < 2:
        missing.append(f"hl processes {len(hl)} < 2")
    heavy = {b: [pdv(r, b, "V1hh-V1n") for r in hl] for b in (8, 16)}
    lite = {b: [pdv(r, b, "V1h-V1n") for r in hl] for b in (8, 16)}
    if any(v is None for b in (8, 16) for v in heavy[b] + lite[b]):
        missing.append("a helper-heavy / helper-lite value is missing")
    b_ok = len(hl) >= 2 and all(v is not None and v >= HEAVY_ADD[b] for b in (8, 16) for v in heavy[b])
    spill = []   # (b) guard: the heavy arm must not spill more than the base
    for r in hl:
        ru = r.get("res_usage") or {}
        for b in (8, 16):
            hh, base = ru.get(f"bs{b}_V1hh"), ru.get(f"bs{b}_V1n")
            if not hh or not base:
                spill.append(f"bs{b} res_usage missing")
            elif hh.get("LOCAL", 0) > base.get("LOCAL", 0) or hh.get("STACK", 0) > base.get("STACK", 0):
                spill.append(f"bs{b} V1hh spills (V1n {base} vs V1hh {hh})")
    spill = sorted(set(spill))
    if any("spills" in s for s in spill):
        b_ok = False
        why.append("(b) INVALID: " + "; ".join(spill))
    elif spill:
        why.append("(b) note: " + "; ".join(spill))
    c_ok = len(hl) >= 2 and all(v is not None and v <= -LITE_CUT[b] for b in (8, 16) for v in lite[b])
    heavy_off = len(hl) >= 2 and all(v is not None and v < HEAVY_FAIL_BS16 for v in heavy[16])
    why.append(f"(b) helper-heavy V1hh-V1n bs16 {heavy[16]} (need >= +{HEAVY_ADD[16]}), bs8 {heavy[8]} (need >= +{HEAVY_ADD[8]}): {b_ok}")
    why.append(f"(c) helper-lite V1h-V1n bs16 {lite[16]} (need <= -{LITE_CUT[16]}), bs8 {lite[8]} (need <= -{LITE_CUT[8]}): {c_ok}")
    iqr = {f"bs{b}": [(lambda v: None if v is None else v[2] < 0)(r["cases"].get(f"bs{b}", {}).get("paired_diff_us", {}).get("V1h-V1n"))
                      for r in hl] for b in (8, 16)}
    why.append("(c) info: IQR of V1h-V1n entirely below 0 per process " + json.dumps(iqr))
    a_ok, a_fail = False, False
    if ncu and all(f"bs{b}" in ncu for b in (8, 16)):
        intra = {b: ncu[f"bs{b}"].get("intra_issue") for b in (8, 16)}
        a_ok = all(v is not None and v >= ISSUE_GATE for v in intra.values())
        a_fail = not a_ok and all(v is not None for v in intra.values())
        if any(v is None for v in intra.values()):
            missing.append("ncu SM-level ratio (sm__inst_executed) missing: intra-SM excess not computable")
        why.append("(a) ncu INTRA-SM excess (smsp issue max/avg / sm inst max/avg) " + json.dumps(intra)
                   + f" (need >= {ISSUE_GATE} at both): {a_ok}; info " + json.dumps(
                       {b: {m: ncu[f'bs{b}'].get(m) for m in ('issue_max_over_avg', 'inst_max_over_avg', 'sm_inst_max_over_avg',
                                                             'sm_cycles_max_over_avg', 'intra_inst', 'warps_max', 'warps_avg')} for b in (8, 16)}))
        for b in (8, 16):   # cross-check (flag only): ncu kernel duration vs the event-timed graph replays of V1n
            dur = ncu[f"bs{b}"].get("duration_ns")
            ev = [r["cases"].get(f"bs{b}", {}).get("median_us", {}).get("V1n") for r in hl]
            ev = [e for e in ev if e]
            if dur and ev:
                d_us = sorted(dur)[len(dur) // 2] / 1000.0
                rel = d_us / statistics.median(ev) - 1
                why.append(f"xcheck bs{b}: ncu {d_us:.1f} us vs events {statistics.median(ev):.1f} us ({100 * rel:+.0f} %)"
                           + (" FLAG > 15 %" if abs(rel) > NCU_XCHECK else ""))
    else:
        missing.append("ncu summary missing / incomplete")
    if a_fail or heavy_off:
        verdict = "FAIL"
        why.append("FAIL reason: " + ("(a) intra-SM issue excess < 1.08" if a_fail else "") + (" " if a_fail and heavy_off else "")
                   + (f"helper-heavy adds < +{HEAVY_FAIL_BS16} us at bs16 in every process" if heavy_off else ""))
    elif a_ok and b_ok and c_ok and not missing:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    if missing:
        why.append("missing: " + "; ".join(missing))
    line = f"K1L_FALSIFIER {verdict} (" + "; ".join(why) + ")"
    print(line, flush=True)
    open(os.path.join(OUT, "k1l_falsifier.txt"), "w").write(line + "\n")
    return 0


if __name__ == "__main__":
    mode = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--decide" in sys.argv:
        sys.exit(decide())
    {"hl": run_hl, "wgs": run_wgs}[mode[0]]()
