#!/usr/bin/env python3
"""MoE round 2 structure-split stamp probe (measurement only; Opus #1, 2026-10-29). bs 1 / 8 / 16 (TINY / TINY2 / MID),
the judge's own case seeds. Splits the feed probe's "structure" (V2f - V3, box 0637) into pieces and decides whether the
A->B readiness wait is the big one (the gate of candidate C1, README.md).

Arms (all CUDA graphs of one okc_run / stream launch; every replay after a READ-ONLY 256 MB L2 flush, torch.sum as in
vj_ab.py; rotating arm order per round; CUDA-event timed):
  V1n  stp_c1b.py, OKC_STP=0, c1b's build for M   (device code = c1b 832a2eae)
  V1s  V1n + OKC_STP=1 (write-only stamps)        -> stamp / no-stamp A/A: V1s - V1n
  V2f  + OKC_FPNOMATH=1 OKC_FPNOFIN=1 (the feed probe's V2f: no math, no final)
  V2fs V2f + OKC_STP=1                            -> A/A: V2fs - V2f
  V3   stp_stream.py ST=0 (= fp_stream's kernel) on c1b's per-CTA unit lists (traced, OKC_FPT build), ring 3 (1 local)
  V3s  V3 + ST=1                                  -> A/A: V3s - V3
Stamps: dbg[c * 32 + k] in ns (make_stp.py / stp_stream.py docstrings); per replay relative to the earliest CTA start;
medians / maxima over CTAs, then medians over replays.

  box:   python3 -u problems/moe_w4a16/round2/stp_run.py          (repo root; jobs.sh stp runs 2 processes + --agree)
  local: OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python problems/moe_w4a16/round2/stp_run.py --local
  agree: python3 problems/moe_w4a16/round2/stp_run.py --agree     (writes GATE_C1 into gate_c1.txt)
"""
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "dev", "probes", "feed_probe_2026-10-29"))
import fp_common as C  # noqa: E402  (local build env before torch; judge seeds; build picker; loader)
import torch  # noqa: E402

sys.path.insert(0, HERE)
import stp_stream  # noqa: E402

STP = os.path.join(HERE, "stp_c1b.py")
STP_MD5 = os.environ.get("STP_MD5", "")  # optional pin (jobs.sh passes the md5 it printed)
ROUNDS = int(os.environ.get("STP_ROUNDS", "150" if not C.LOCAL else "12"))
WARM = 3
SHAPES = [int(s) for s in os.environ.get("STP_SHAPES", "1,8,16").split(",")]
OUT = os.path.join(ROOT, "h200", "results", "round2_opus1") if not C.LOCAL else os.path.join(HERE, "results_local")
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['STP_PROC']}" if os.environ.get("STP_PROC") else "")
W = 32
ARMS = ["V1n", "V1s", "V2f", "V2fs", "V3", "V3s"]
STAMPED = {"V1s": "V1n", "V2fs": "V2f", "V3s": "V3"}
# pre-registered gate (README.md): C1 runs only if the readiness wait is the big piece
GATE_MIN_US, GATE_AA_US, GATE_SHAPES = 1.5, 0.5, 2
# tightened 2026-10-29 (orchestrator, KernelLab 29zm / 29zn): a shape passes only if BIG, the stamp A/A AND IDLE hold
# there; IDLE = the median CTA's idle-HBM time during its first-B wait, from where C1 would issue (max(spin entry, helper
# credit)), with A demand + B streaming counted, >= 1.0 us, and no missing helper-credit stamp. GO = >= 2 passing shapes
GATE_IDLE_US = 1.0
# ESTIMATE: CTAs still streaming that saturate HBM (peak 3.8 TB/s, V3 MEASURED 0637 / ~110 GB/s per CTA: Little's law,
# 3 x 36 KB in flight at ~1 us unloaded latency); 54 (~70 GB/s per CTA) is reported as the sensitivity
NSAT, NSAT_HI, NPTS = 35, 54, 128
CTA_SLOTS = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18)   # times (us from the replay's earliest start)
CTA_DUR = (14, 15, 19, 20)                                        # spin sum (us), spin count, weight-wait A / B (us)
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


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def mx(v):
    v = [x for x in v if x is not None]
    return max(v) if v else None


def overlap_metrics(rows):
    """KernelLab 29zm, per CTA c that reaches a first B job (spin window [s10, s11], s11 >= s10; a ready job gives a zero
    window): the CTAs still in phase A during it, and how idle HBM is.
      streamA(t) = CTAs whose last A unit has not landed (slot 9: still streaming A weights)
      demandA(t) = CTAs whose consumers have not finished A (slot 2: still issuing; includes their ring's B refills)
      streamB(t) = CTAs already streaming B: B-start <= t < last B landed (s13), B-start = s11 if > 0 else s12 (KernelLab 29zn F1)
      idle(t) = 1 - min(1, (demandA(t) + streamB(t)) / NSAT)   (ESTIMATE NSAT, see the constants)
    idle_wait = integral of idle over [s10, s11]; idle_c1 = the same from max(s10, s17) (helper credit = where C1 issues);
    idle_c1_Aonly = idle_c1 with demandA only (the size of the F1 correction). ov_no_credit = CTAs with a wait window but no
    helper-credit stamp (their idle_c1 window falls back to the spin start: the gate then treats the shape as not idle, F3)."""
    import numpy as np
    a = np.asarray(rows, dtype=np.float64)
    sel = (a[:, 10] > 0) & (a[:, 11] >= a[:, 10])
    if not sel.any():
        return {}
    la, ad = np.sort(a[a[:, 9] > 0, 9]), np.sort(a[a[:, 2] > 0, 2])
    w0, w1 = a[sel, 10], a[sel, 11]
    u0 = np.minimum(np.where(a[sel, 17] > 0, np.maximum(w0, a[sel, 17]), w0), w1)
    fr = (np.arange(NPTS) + 0.5) / NPTS
    bst = np.where(a[:, 11] > 0, a[:, 11], a[:, 12])
    okb = (bst > 0) & (a[:, 13] > 0)
    b0, b1 = np.sort(bst[okb]), np.sort(a[okb, 13])

    def pts(lo, hi):
        return lo[:, None] + (hi - lo)[:, None] * fr[None, :]

    def cnt(arr, lo, hi):  # per CTA x sample point: how many stamps of arr lie after t
        return arr.size - np.searchsorted(arr, pts(lo, hi), side="right")

    def cnt_b(lo, hi):  # per CTA x sample point: CTAs streaming B (B-start <= t < s13)
        tt = pts(lo, hi)
        return np.searchsorted(b0, tt, side="right") - np.searchsorted(b1, tt, side="right")

    def idle(lo, hi, sat, with_b=True):
        dem = cnt(ad, lo, hi) + (cnt_b(lo, hi) if with_b else 0)
        return (1.0 - np.minimum(1.0, dem / sat)).mean(axis=1) * (hi - lo) / 1000.0
    nA, nD, nB = cnt(la, w0, w1).mean(axis=1), cnt(ad, w0, w1).mean(axis=1), cnt_b(w0, w1).mean(axis=1)
    m = {"ov_wait": float(np.median((w1 - w0) / 1000.0)), "ov_n_streamA": float(np.median(nA)),
         "ov_n_demandA": float(np.median(nD)), "ov_n_streamB": float(np.median(nB)),
         "ov_frac_streamA": float(np.median(nA)) / a.shape[0],
         "idle_wait": float(np.median(idle(w0, w1, NSAT))), "idle_c1": float(np.median(idle(u0, w1, NSAT))),
         "idle_c1_Aonly": float(np.median(idle(u0, w1, NSAT, with_b=False))),
         "idle_c1_nsat54": float(np.median(idle(u0, w1, NSAT_HI))), "ov_ctas": int(sel.sum()),
         "ov_no_credit": int((a[sel, 17] <= 0).sum())}
    ok = (a[:, 17] > 0) & (a[:, 9] > 0)
    if ok.any():
        m["a_exposed"] = float(np.median((a[ok, 17] - a[ok, 9]) / 1000.0))  # helper credit - last A landed = A tail + credit lag
    return m


def cta_dump(h):
    """h: ROUNDS x G x 32 int64 stamps -> ROUNDS x G x (len(CTA_SLOTS) + len(CTA_DUR)) float32. Times (CTA_SLOTS, us from
    the replay's earliest start): NaN = missing. Durations (CTA_DUR: spin sum us, spin count, weight-wait A / B us): 0 when
    missing (not NaN)."""
    import numpy as np
    h = h.astype(np.float64)
    st = h[:, :, 0]
    t0 = np.where(st > 0, st, np.inf).min(axis=1)
    tm = h[:, :, list(CTA_SLOTS)]
    tm = np.where(tm > 0, (tm - t0[:, None, None]) / 1000.0, np.nan)
    du = h[:, :, list(CTA_DUR)].copy()
    du[:, :, [0, 2, 3]] /= 1000.0
    return np.concatenate([tm, du], axis=2).astype(np.float32)


def replay_metrics(rows, kind):
    """rows: G x 32 int64 stamps of one replay -> dict of us values (None when a stamp is missing)"""
    starts = [r[0] for r in rows if r[0] > 0]
    if not starts:
        return None
    t0 = min(starts)

    def col(k):
        return [(r[k] - t0) / 1000.0 if r[k] > 0 else None for r in rows]
    m = {}
    if kind == "c1b":
        s = {k: col(k) for k in (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18)}
        spin = [r[14] / 1000.0 if r[15] > 0 else None for r in rows]
        spin1 = [(r[11] - r[10]) / 1000.0 if r[10] > 0 and r[11] > 0 else None for r in rows]
        mwa = [r[19] / 1000.0 if r[8] > 0 else None for r in rows]
        mwb = [r[20] / 1000.0 if r[12] > 0 else None for r in rows]

        def pd(a, b):  # per-CTA s[a] - s[b]
            return [(x - y) if x is not None and y is not None else None for x, y in zip(s[a], s[b])]
        m.update({"start_skew": mx(col(0)), "routed": med(s[1]),
                  "first_a": med(s[8]), "first_a_max": mx(s[8]), "last_a": med(s[9]), "last_a_max": mx(s[9]),
                  "a_done": med(s[2]), "a_done_max": mx(s[2]),
                  "spin_first": med(spin1), "spin_sum": med(spin), "spin_sum_max": mx(spin),
                  "spin_sum_mean": statistics.fmean([x for x in spin if x is not None]) if any(x is not None for x in spin) else None,
                  "first_b": med(s[12]), "last_b": med(s[13]), "last_b_max": mx(s[13]),
                  "b_done": med(s[3]), "b_done_max": mx(s[3]),
                  "arrive_max": mx(s[16]), "pass": med(s[4]), "exit": med(s[5]), "exit_max": mx(s[5]),
                  # reconciliation with design_kimi.md 1.2 (per CTA vs difference of medians)
                  "own_a_to_b": med(pd(12, 2)), "b_after_last_a": None if mx(s[2]) is None or med(s[12]) is None else med(s[12]) - mx(s[2]),
                  "credit_lag": med(pd(17, 2)), "credit_lag_max": mx(pd(17, 2)),
                  "a_tail": med(pd(2, 9)), "b_tail": med(pd(3, 13)), "helper_b_lag": med(pd(18, 3)),
                  "a_span": med(pd(2, 8)), "b_span": med(pd(3, 12)), "mw_a": med(mwa), "mw_b": med(mwb)})
        m["b_end_spread"] = None if m["last_b_max"] is None else m["last_b_max"] - m["last_b"]
        m["a_end_spread"] = None if m["a_done_max"] is None else m["a_done_max"] - m["a_done"]
        m["barrier"] = None if m["pass"] is None or m["arrive_max"] is None else m["pass"] - m["arrive_max"]
        m["final_exit"] = None if m["exit_max"] is None or m["pass"] is None else m["exit_max"] - m["pass"]
        m["a_stream_bound"] = None if not m["a_span"] or m["mw_a"] is None else m["mw_a"] / m["a_span"]
        m["b_stream_bound"] = None if not m["b_span"] or m["mw_b"] is None else m["mw_b"] / (m["b_span"])
        m.update(overlap_metrics(rows))
    else:
        f, la, ll, ex = col(8), col(9), col(13), col(5)
        m.update({"start_skew": mx(col(0)), "first_a": med(f), "first_a_max": mx(f), "last_a": med(la), "last_a_max": mx(la),
                  "last_b": med(ll), "last_b_max": mx(ll), "exit": med(ex), "exit_max": mx(ex)})
        m["b_end_spread"] = None if m["last_b_max"] is None else m["last_b_max"] - m["last_b"]
    return m


def summarize(per):
    keys = sorted({k for p in per if p for k in p})
    out = {}
    for k in keys:
        v = [p[k] for p in per if p and p.get(k) is not None]
        out[k] = round(statistics.median(v), 3) if v else None
    if any(p and "ov_no_credit" in p for p in per):
        out["ov_no_credit"] = max(p.get("ov_no_credit", 0) for p in per if p)  # max over replays (F3)
    return out


def probe_defines(mod, M, sfx):
    """the stamp probe's builds for M tokens: T (c1b + FPT trace), V1n, V1s, V2f, V2fs (c1b's skinny build for M)"""
    b = C.base_defines(mod, M, sfx)
    assert "-DOKC_WGS=1" not in b, "the stamp probe covers the skinny builds only"
    stamp = ("-DOKC_STP=1",)
    v2f = b + C.V2_EXTRA + C.V2F_EXTRA
    return {"T": b + C.TRACE_EXTRA + tuple(sfx), "V1n": b + tuple(sfx), "V1s": b + stamp + tuple(sfx),
            "V2f": v2f + tuple(sfx), "V2fs": v2f + stamp + tuple(sfx)}


def all_probe_builds(mod, sfx, shapes=None):
    out = []
    for M in (shapes or SHAPES):
        for d in probe_defines(mod, M, sfx).values():
            if d not in out:
                out.append(d)
    return out


def main():
    try:
        clk = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        clk = f"n/a ({ex})"
    md5 = C.md5(STP)
    log(f"STP_START local={C.LOCAL} gpu/clocks: {clk} rounds={ROUNDS} shapes={SHAPES} stp_c1b {md5[:8]}")
    if STP_MD5:
        assert md5.startswith(STP_MD5), f"stp_c1b.py md5 {md5} != pinned {STP_MD5}"
    mod = C.load(STP, "r2s")
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    ns = 1 if C.LOCAL else mod.MAIN_NS
    log(f"STP_PREPARED grid={G} sfx={sfx} ring={ns}")
    defs = lambda M: probe_defines(mod, M, sfx)  # noqa: E731
    builds = all_probe_builds(mod, sfx)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(mod._ext, builds))
    sx = stp_stream.ext()
    log(f"STP_BUILT {len(builds)} probe builds + stream kernel")
    scratch2 = mod._make_scratch(dev)
    dbg_t = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    dbg = {a: torch.zeros(G * W, dtype=torch.int64, device=dev) for a in STAMPED}
    flush = torch.ones(64 * 1024, 1024, device=dev)   # 256 MB, READ by torch.sum (vj_ab.py's flush; no dirty lines)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    cta = {}  # per-CTA stamps of the stamped arms (stp_cta_<tag>.npz: ROUNDS x G x slots, see CTA_SLOTS / CTA_DUR)
    res = {"clocks": clk, "grid": G, "rounds": ROUNDS, "local": C.LOCAL, "tag": TAG, "stp_c1b_md5": md5,
           "stp_stream_md5": C.md5(stp_stream.__file__), "flush": "read-only torch.sum 256 MB", "cases": {}}
    wt = {"wAu": state["w"][10], "wBu": state["w"][11], "wAf": state["w"][8], "wBf": state["w"][9]}
    if len(state["w"]) > 13:
        wt.update({"wAs": state["w"][12], "wBs": state["w"][13]})

    def which(a):
        for k, v in wt.items():
            if v.data_ptr() <= a < v.data_ptr() + v.numel() * v.element_size():
                return k
        return "?"
    for bs in SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        d = defs(bs)
        # ---- c1b's per-CTA unit lists (trace build = c1b + FPT_REC), output checked
        et = mod._ext(d["T"])
        dbg_t.zero_()
        out_t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        et.okc_run(state["w"], list(state["scratch"]) + [dbg_t], x, ids, tw, out_t, state["lo"], state["cnt"], G)
        torch.cuda.synchronize()
        cnt = dbg_t[:G].cpu().tolist()
        assert max(cnt) <= C.FPT_CAP, f"trace cap {max(cnt)}"
        tab = dbg_t[G:].view(G, C.FPT_CAP).cpu()
        lists = [tab[b, :cnt[b]].tolist() for b in range(G)]
        ok_t, msg_t = C.reference.check_implementation(data, out_t, weights)
        nA = []
        for b, l in enumerate(lists):
            kinds = [which(a) for a in l]
            assert "?" not in kinds, f"CTA {b}: unit outside the weight tensors"
            a_n = sum(1 for k in kinds if k.startswith("wA"))
            assert all(k.startswith("wA") for k in kinds[:a_n]) and all(k.startswith("wB") for k in kinds[a_n:]), \
                f"CTA {b}: A and B units interleave"
            nA.append(a_n)
        t3, s3 = stp_stream.table(lists, dev)
        assert stp_stream.lists_from_table(t3.cpu().tolist(), s3, G) == lists
        nA_t = torch.tensor(nA, dtype=torch.int32, device=dev)
        l2h = 0 if "-DOKC_L2H=0" in d["V1n"] else 1
        st = {"bs": bs, "build": " ".join(d["V1n"]), "units": sum(map(len, lists)),
              "units_per_cta_min_med_max": [min(map(len, lists)), statistics.median(list(map(len, lists))), max(map(len, lists))],
              "A_units_per_cta_min_med_max": [min(nA), statistics.median(nA), max(nA)], "trace_ref_ok": bool(ok_t)}
        log(f"STP_TRACE bs{bs}: " + json.dumps(st))
        # ---- arms
        e = {a: mod._ext(d[a]) for a in ("V1n", "V1s", "V2f", "V2fs")}
        outs = {a: torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev) for a in ("V1n", "V1s", "V2f", "V2fs")}
        sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
        none64 = torch.zeros(G * W, dtype=torch.int64, device=dev)
        fns = {
            "V1n": lambda: e["V1n"].okc_run(state["w"], state["scratch"], x, ids, tw, outs["V1n"], state["lo"], state["cnt"], G),
            "V1s": lambda: e["V1s"].okc_run(state["w"], list(state["scratch"]) + [dbg["V1s"]], x, ids, tw, outs["V1s"],
                                            state["lo"], state["cnt"], G),
            "V2f": lambda: e["V2f"].okc_run(state["w"], scratch2, x, ids, tw, outs["V2f"], state["lo"], state["cnt"], G),
            "V2fs": lambda: e["V2fs"].okc_run(state["w"], list(scratch2) + [dbg["V2fs"]], x, ids, tw, outs["V2fs"],
                                              state["lo"], state["cnt"], G),
            "V3": lambda: sx.stp_stream_run(t3, s3, sink, none64, nA_t, G, ns, l2h, 0),
            "V3s": lambda: sx.stp_stream_run(t3, s3, sink, dbg["V3s"], nA_t, G, ns, l2h, 1),
        }
        graphs = {a: graph(fns[a]) for a in ARMS}
        for a in ("V1n", "V1s"):
            ok, msg = C.reference.check_implementation(data, outs[a], weights)
            st[f"{a}_ref_ok"] = bool(ok)
            if not ok:
                log(f"STP_REF_FAIL {a} bs{bs}: {msg}")
        hist = {a: torch.zeros((ROUNDS, G * W), dtype=torch.int64, device=dev) for a in STAMPED}
        times = {a: [] for a in ARMS}
        for r in range(ROUNDS):
            order = ARMS[r % len(ARMS):] + ARMS[:r % len(ARMS)]
            for a in order:
                if a in dbg:
                    dbg[a].zero_()
                torch.sum(flush, dim=0, out=fsink)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                graphs[a].replay()
                e1.record()
                torch.cuda.synchronize()
                times[a].append(e0.elapsed_time(e1) * 1000.0)
                if a in dbg:
                    hist[a][r].copy_(dbg[a])
        torch.cuda.synchronize()
        row = {"stats": st, "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "iqr_us": {a: round(q(v, 2) - q(v, 0), 3) for a, v in times.items()}}
        pairs = {"V1s-V1n": ("V1s", "V1n"), "V2fs-V2f": ("V2fs", "V2f"), "V3s-V3": ("V3s", "V3"),
                 "V1n-V2f": ("V1n", "V2f"), "V2f-V3": ("V2f", "V3")}
        row["paired_diff_us"] = {}
        for k, (a, b) in pairs.items():
            dd = [x_ - y_ for x_, y_ in zip(times[a], times[b])]
            row["paired_diff_us"][k] = [round(statistics.median(dd), 3), round(q(dd, 0), 3), round(q(dd, 2), 3)]
        for a in STAMPED:
            cta[f"{a}_bs{bs}"] = cta_dump(hist[a].view(ROUNDS, G, W).cpu().numpy())
            h = hist[a].view(ROUNDS, G, W).cpu().tolist()
            per = [replay_metrics(h[r], "stream" if a == "V3s" else "c1b") for r in range(ROUNDS)]
            row[a] = summarize(per)
            row[a]["replays_with_stamps"] = sum(1 for p in per if p)
        s1, s2, s3_ = row["V1s"], row["V2fs"], row["V3s"]

        def sub(a, b):
            return None if a is None or b is None else round(a - b, 3)
        row["split"] = {
            "V1s_wait": s1.get("spin_sum"), "V1s_b_end_spread": s1.get("b_end_spread"), "V1s_barrier": s1.get("barrier"),
            "prologue_V2fs-V3s": sub(s2.get("first_a"), s3_.get("first_a")),
            "V2fs_wait": s2.get("spin_sum"), "V2fs_b_end_spread": s2.get("b_end_spread"), "V2fs_barrier": s2.get("barrier"),
            "V3s_b_end_spread": s3_.get("b_end_spread"),
            "last_a_max_V2fs-V3s": sub(s2.get("last_a_max"), s3_.get("last_a_max")),
            "end_V2fs_exit_max-V3s_exit_max": sub(s2.get("exit_max"), s3_.get("exit_max")),
            "V1s_own_a_to_b": s1.get("own_a_to_b"), "V1s_b_after_last_a": s1.get("b_after_last_a"),
            "V1s_a_end_spread": s1.get("a_end_spread"), "V1s_credit_lag": s1.get("credit_lag"),
            "V1s_a_tail": s1.get("a_tail"), "V1s_b_tail": s1.get("b_tail"), "V2fs_a_tail": s2.get("a_tail"),
            "V1s_a_stream_bound": s1.get("a_stream_bound"), "V1s_b_stream_bound": s1.get("b_stream_bound"),
            "V2fs_a_stream_bound": s2.get("a_stream_bound"),
            "V1s_ov_wait": s1.get("ov_wait"), "V1s_n_streamA": s1.get("ov_n_streamA"), "V1s_n_demandA": s1.get("ov_n_demandA"),
            "V1s_frac_streamA": s1.get("ov_frac_streamA"), "V1s_idle_wait": s1.get("idle_wait"),
            "V1s_idle_c1": s1.get("idle_c1"), "V1s_idle_c1_nsat54": s1.get("idle_c1_nsat54"),
            "V1s_idle_c1_Aonly": s1.get("idle_c1_Aonly"), "V1s_n_streamB": s1.get("ov_n_streamB"),
            "V1s_no_credit": s1.get("ov_no_credit"),
            "V1s_a_exposed": s1.get("a_exposed"), "V2fs_idle_c1": s2.get("idle_c1"),
        }
        res["cases"][f"bs{bs}"] = row
        log(f"STP_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "iqr_us", "paired_diff_us", "split")}))
        log(f"STP_STAMPS bs{bs}: " + json.dumps({a: row[a] for a in STAMPED}))
        del graphs
        torch.cuda.empty_cache()
        res["gate"] = gate(res)
        res["elapsed_s"] = round(time.time() - T0, 1)
        json.dump(res, open(os.path.join(OUT, f"stp_{TAG}.json"), "w"), indent=1)
        import numpy as np
        np.savez_compressed(os.path.join(OUT, f"stp_cta_{TAG}.npz"), slots=np.array(CTA_SLOTS + CTA_DUR), **cta)
    table(res)
    log(f"STP_DONE {OUT} ({'LOCAL sm_120: iteration only' if C.LOCAL else 'H200'})")


def gate(res):
    """pre-registered (README.md), per shape bs of 1 / 8 / 16:
    BIG = V1s readiness wait (median CTA, summed over ALL its B-job entries) >= 1.5 us and >= every other measured piece
          (V1s B-end spread, V1s barrier, prologue V2fs - V3s);
    AA  = stamp A/A |V1s - V1n| <= 0.5 us;
    IDLE = V1s median CTA idle-HBM time during its FIRST-B wait from C1's issue point (idle_c1: demand = CTAs not done
          with A + CTAs streaming B, NSAT 35) >= 1.0 us, and no CTA of any replay lacks the helper-credit stamp.
    GO if BIG and AA and IDLE hold at the SAME shape for >= 2 of the 3 shapes (KernelLab 29zn F1-F3)."""
    per = {}
    for k, r in res["cases"].items():
        sp = r["split"]
        w = sp["V1s_wait"]
        others = [v for v in (sp["V1s_b_end_spread"], sp["V1s_barrier"], sp["prologue_V2fs-V3s"]) if v is not None]
        aa = r["paired_diff_us"]["V1s-V1n"][0]
        idle, nocred = sp.get("V1s_idle_c1"), sp.get("V1s_no_credit")
        per[k] = {"wait": w, "max_other": max(others) if others else None, "aa": aa,
                  "aa_ok": abs(aa) <= GATE_AA_US,
                  "big": w is not None and w >= GATE_MIN_US and (not others or w >= max(others)),
                  "idle_c1": idle, "idle_c1_Aonly": sp.get("V1s_idle_c1_Aonly"), "no_credit": nocred,
                  "idle_ok": idle is not None and idle >= GATE_IDLE_US and nocred == 0}
        per[k]["pass"] = per[k]["big"] and per[k]["aa_ok"] and per[k]["idle_ok"]
    n = sum(1 for v in per.values() if v["pass"])
    return {"per_shape": per, "n_pass": n, "decision": "GO" if n >= GATE_SHAPES else "SKIP"}


def table(res):
    print("\n| bs | V1n | V1s-V1n | V2fs-V2f | V3s-V3 | V2f-V3 | V1s wait (sum) | first spin | B-end spread | barrier | "
          "prologue V2fs-V3s | V2fs wait | V3s B-end spread | big | own A->B | B after last A | A spread | credit lag | "
          "A tail | B tail | A wait-on-weights frac | B frac | CTAs streaming A in wait | idle HBM in wait | idle from C1 issue "
          "(gate, A+B) | idle A only | idle NSAT54 | CTAs streaming B in wait | no-credit CTAs | A exposed (tail + credit) | "
          "idle ok | shape passes |", flush=True)
    print("|---" * 32 + "|", flush=True)
    for k, r in res["cases"].items():
        p, sp, g = r["paired_diff_us"], r["split"], res["gate"]["per_shape"][k]
        print(f"| {k} | {r['median_us']['V1n']} | {p['V1s-V1n'][0]} | {p['V2fs-V2f'][0]} | {p['V3s-V3'][0]} | {p['V2f-V3'][0]} | "
              f"{sp['V1s_wait']} | {r['V1s'].get('spin_first')} | {sp['V1s_b_end_spread']} | {sp['V1s_barrier']} | "
              f"{sp['prologue_V2fs-V3s']} | {sp['V2fs_wait']} | {sp['V3s_b_end_spread']} | {g['big'] and g['aa_ok']} | "
              f"{sp['V1s_own_a_to_b']} | {sp['V1s_b_after_last_a']} | {sp['V1s_a_end_spread']} | {sp['V1s_credit_lag']} | "
              f"{sp['V1s_a_tail']} | {sp['V1s_b_tail']} | {sp['V1s_a_stream_bound']} | {sp['V1s_b_stream_bound']} | "
              f"{sp['V1s_n_streamA']} | {sp['V1s_idle_wait']} | {sp['V1s_idle_c1']} | {sp['V1s_idle_c1_Aonly']} | "
              f"{sp['V1s_idle_c1_nsat54']} | {sp['V1s_n_streamB']} | {sp['V1s_no_credit']} | {sp['V1s_a_exposed']} | "
              f"{g['idle_ok']} | {g['pass']} |", flush=True)
    print("STP_GATE " + json.dumps(res["gate"]), flush=True)


def agree():
    """S3: GO only if every process says GO (DISAGREE -> SKIP, flagged); writes gate_c1.txt for jobs.sh c1 lines"""
    import glob
    fs = sorted(glob.glob(os.path.join(OUT, "stp_h200_p[0-9].json" if not C.LOCAL else "stp_local*.json")))
    rs = [json.load(open(f)) for f in fs]
    print("STP_AGREE files:", [(os.path.basename(f), r.get("rounds"), list(r.get("cases", {}))) for f, r in zip(fs, rs)], flush=True)
    complete = [r for r in rs if set(r.get("cases", {})) == {f"bs{b}" for b in (1, 8, 16)}]
    dec = [r["gate"]["decision"] for r in complete]
    if len(complete) < (1 if C.LOCAL else 2):
        final, why = "SKIP", f"fewer than 2 complete process results ({len(complete)})"
    elif len(set(dec)) != 1:
        final, why = "SKIP", f"DISAGREE {dec}"
    else:
        final, why = dec[0], f"all {len(dec)} processes agree"
    bad_ref = [k for r in complete for k, c in r["cases"].items()
               if not (c["stats"].get("V1n_ref_ok") and c["stats"].get("V1s_ref_ok") and c["stats"].get("trace_ref_ok"))]
    if bad_ref:
        final, why = "SKIP", f"reference check failed at {sorted(set(bad_ref))}"
    line = f"GATE_C1 {final} ({why}; wait / idle_c1 / shape pass per shape " + json.dumps(
        [{k: [v["wait"], v.get("idle_c1"), v.get("pass")] for k, v in r["gate"]["per_shape"].items()} for r in complete]) + ")"
    print(line, flush=True)
    open(os.path.join(OUT, "gate_c1.txt"), "w").write(line + "\n")
    return 0 if not bad_ref and len(complete) >= (1 if C.LOCAL else 2) else 1


if __name__ == "__main__":
    if "--agree" in sys.argv:
        sys.exit(agree())
    main()
