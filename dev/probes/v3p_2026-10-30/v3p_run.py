#!/usr/bin/env python3
"""U01 "V3p" falsifier (combined plan C4; Sonnet.md Idea 1). MEASUREMENT ONLY, no candidate, no okc.
bs 8 (TINY2) and 16 (MID), the judge's case seeds; c1b's per-CTA unit lists from the stamp probe's trace build (stp_c1b.py);
every replay a CUDA graph of one launch after a READ-ONLY 256 MB flush (torch.sum over a ones tensor, never flush.add_);
rotating arm order per round; CUDA-event timed.
Arms:
  V3   fp_stream.py's kernel, unstamped (the pre-registered baseline; event time)
  V3s  stp_stream.py ST=1 (fp_stream's kernel + write-only stamps)              <- baseline of the decision rule (exit_max)
  Q0s  v3p_stream.py ST=2, pool OFF, stamps, NO ulog (the new kernel's structure without the pool: A/A for the kernel change)
  Q0   same, ST=0 (no stamps)
  P    v3p_stream.py ST=0, job-local pool of the last E=2 units per CTA and phase, no stamps (event time)
  Ps   same, ST=2 (stamps, NO ulog: same write-only traffic as V3s)              <- V3p of the decision rule
  Xs   rider: pool forced cross-job (one pool per phase for all CTAs), ST=2
  Pc / Xc  CHECK arms (ST=1: stamps + ulog = the exactly-once multiset check); never part of the decision
PRE-REGISTERED (Sonnet.md Idea 1 + combined plan C4; do not change): GO if V3 - V3p on exit_max (stamped arms V3s - Ps,
median over replays of the per-replay max over CTAs of exit relative to the earliest start) is >= 0.6 us at bs16 AND
>= 0.4 us at bs8, in BOTH processes; FAIL if <= 0.2 us at bs16 in either process; else INCONCLUSIVE. Reported beside it
(never replacing it): V3 - P in event time, Q0s - Ps (pool effect with the kernel structure held), V3s - Q0s (kernel-structure
confound), per-phase stamps (where the time moved) and the pool equivalence check (issued-address multiset == c1b's).
  box:   python3 -u dev/probes/v3p_2026-10-30/v3p_run.py            (repo root; V3P_PROC=k names the result files)
  local: OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python dev/probes/v3p_2026-10-30/v3p_run.py --local   (sm_120: iteration only)
  agree: python3 dev/probes/v3p_2026-10-30/v3p_run.py --agree
"""
import hashlib
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R2 = os.path.join(ROOT, "problems", "moe_w4a16", "round2")
sys.path.insert(0, R2)
import stp_run as S  # noqa: E402  (fp_common + torch + stp_stream; box / --local mode from argv)

C, torch = S.C, S.torch
sys.path.insert(0, HERE)
import v3p_stream  # noqa: E402

PINS = {os.path.join(R2, "stp_c1b.py"): "bd1ed7c1", os.path.join(R2, "stp_stream.py"): "2fecea3a",
        os.path.join(R2, "stp_run.py"): "032ca508", os.path.join(ROOT, "dev", "probes", "feed_probe_2026-10-29", "fp_stream.py"): "97e6ea4a"}
for _p, _m in PINS.items():
    assert C.md5(_p).startswith(_m), f"{_p} changed ({C.md5(_p)} != {_m}...)"
ROUNDS = int(os.environ.get("V3P_ROUNDS", "120" if not C.LOCAL else "12"))
SHAPES = [int(s) for s in os.environ.get("V3P_SHAPES", "8,16").split(",")]
E = int(os.environ.get("V3P_E", "2"))
OUT = os.path.join(ROOT, "h200", "results", "v3p_2026-10-30") if not C.LOCAL else os.environ.get("V3P_OUT", os.path.join(HERE, "results_local"))
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['V3P_PROC']}" if os.environ.get("V3P_PROC") else "")
ARMS = ["V3", "V3s", "Q0s", "Q0", "P", "Ps", "Xs", "Pc", "Xc"]
STAMPED = ["V3s", "Q0s", "Ps", "Xs", "Pc", "Xc"]
ULOGARMS = ("Pc", "Xc")                       # ST=1: the only arms that store the issued-address log
ARM_KERNEL = {"Q0s": ("off", 2), "Q0": ("off", 0), "P": ("job", 0), "Ps": ("job", 2), "Xs": ("phase", 2),
              "Pc": ("job", 1), "Xc": ("phase", 1)}     # v3p_stream arms -> (pool table mode = counter set, ST)
GO_BS16, GO_BS8, FAIL_BS16 = 0.6, 0.4, 0.2   # us, pre-registered
TICK = 0.256                                  # box globaltimer quantum (us): the median of 120 replays moves in 0.128 steps
HANG_S = float(os.environ.get("V3P_HANG_S", "10"))   # (env only for the local hang-guard test)                                 # one warm-up replay per arm must finish within this, else V3P_INVALID hang + exit 3
W = 32
CNT0 = v3p_stream.CNT0
SLOTS = (0, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def metrics(h, pooled, mask=None):
    """h: ROUNDS x G x 32 int64 stamps (ns) of one stamped arm -> {metric: median over replays (us)}; also the pool unit counts"""
    import numpy as np
    h = h.astype(np.float64)
    t0 = np.where(h[:, :, 0] > 0, h[:, :, 0], np.inf).min(axis=1)

    def rel(k):
        v = h[:, :, k]
        return np.where(v > 0, (v - t0[:, None]) / 1000.0, np.nan)
    ex, lb, la, fa = rel(5), rel(13), rel(9), rel(8)
    pa, ps_a, pb, ps_b = rel(11), rel(10), rel(14), rel(12)   # producer: pool-A exhausted / static-A issued / pool-B exhausted / static-B issued
    m = {"exit_max": np.nanmax(ex, 1), "exit_median": np.nanmedian(ex, 1), "exit_mean": np.nanmean(ex, 1), "last_b_max": np.nanmax(lb, 1),
         "last_b_median": np.nanmedian(lb, 1), "last_a_max": np.nanmax(la, 1), "last_a_median": np.nanmedian(la, 1),
         "first_a_max": np.nanmax(fa, 1), "first_a_median": np.nanmedian(fa, 1),
         "exit_minus_last_b_max": np.nanmax(ex - lb, 1),
         "static_a_issued_max": np.nanmax(ps_a, 1), "pool_a_done_max": np.nanmax(pa, 1), "pool_a_done_median": np.nanmedian(pa, 1),
         "pool_a_phase_median": np.nanmedian(pa - ps_a, 1), "pool_a_phase_max": np.nanmax(pa - ps_a, 1),
         "static_b_issued_max": np.nanmax(ps_b, 1), "pool_b_done_max": np.nanmax(pb, 1), "pool_b_done_median": np.nanmedian(pb, 1),
         "pool_b_phase_median": np.nanmedian(pb - ps_b, 1), "pool_b_phase_max": np.nanmax(pb - ps_b, 1)}
    m["last_b_spread"] = m["last_b_max"] - m["last_b_median"]
    m["last_a_spread"] = m["last_a_max"] - m["last_a_median"]
    if pooled:
        # round trip of the failing claim (issue -> result), per CTA; the EARLY claim (issued before the last static slot wait, flag 25 / 26)
        # also contains that slot wait + TMA issue, so it is left out here and counted in fail_claim_early_a / b (CTAs per replay, median)
        ea, eb = h[:, :, 25] > 0, h[:, :, 26] > 0
        c_a, c_b = np.where(ea, np.nan, rel(16) - rel(15)), np.where(eb, np.nan, rel(18) - rel(17))
        m["fail_claim_early_a"], m["fail_claim_early_b"] = ea.sum(1).astype(float), eb.sum(1).astype(float)
        m["fail_claim_rtt_a_median"], m["fail_claim_rtt_a_max"] = np.nanmedian(c_a, 1), np.nanmax(c_a, 1)
        m["fail_claim_rtt_b_median"], m["fail_claim_rtt_b_max"] = np.nanmedian(c_b, 1), np.nanmax(c_b, 1)
        m["pool_b_after_last_b_median"] = np.nanmedian(rel(14) - lb, 1)   # producer saw the B pool empty minus the last B landing (<0: the claim is hidden)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # all-NaN rows (every failing claim early) -> NaN, reported as such
        out = {k: round(float(np.nanmedian(v)), 3) for k, v in m.items()}
    ok = [(h[:, :, k] > 0).all(axis=1) for k in (0, 5, 8, 9, 13)]
    if pooled:   # claim / pool stamps exist for the CTAs that have a pool in that phase (mask = [A mask, B mask] over CTAs)
        for k, msk in ((10, 0), (11, 0), (15, 0), (16, 0), (12, 1), (14, 1), (17, 1), (18, 1)):
            ok.append((h[:, :, k][:, mask[msk]] > 0).all(axis=1))
    out["replays_with_all_stamps"] = int(np.logical_and.reduce(ok).sum())
    out["replays"] = int(h.shape[0])
    out["pool_claims_A_per_replay"] = float(np.median(h[:, :, 21].sum(axis=1)))
    out["pool_claims_B_per_replay"] = float(np.median(h[:, :, 22].sum(axis=1)))
    out["pool_claims_total_per_replay_set"] = sorted({int(x) for x in (h[:, :, 21] + h[:, :, 22]).sum(axis=1)})
    out["units_consumed_per_replay"] = sorted({int(x) for x in h[:, :, 23].sum(axis=1)})
    out["units_per_cta_max_dyn"] = int(h[:, :, 23].max())
    return out


def exit_series(h):
    """per-replay exit_max (us, latest CTA exit minus the earliest CTA start of that replay) of one stamped arm"""
    import numpy as np
    h = h.astype(np.float64)
    t0 = np.where(h[:, :, 0] > 0, h[:, :, 0], np.inf).min(axis=1)
    return np.nanmax(np.where(h[:, :, 5] > 0, (h[:, :, 5] - t0[:, None]) / 1000.0, np.nan), axis=1)


def paired(x, y):
    """paired per-replay difference x - y (same round r): median, p25, p75 and MEAN (the median moves in TICK / 2 steps, the mean dithers below one tick)"""
    import numpy as np
    d = x - y
    return {"median": round(float(np.median(d)), 3), "mean": round(float(np.mean(d)), 3), "p25": round(float(np.percentile(d, 25)), 3),
            "p75": round(float(np.percentile(d, 75)), 3), "n": int(d.size)}


def checksum_ref(addrs):
    m = (1 << 64) - 1

    def sgn(v):
        v &= m
        return v - (1 << 64) if v >> 63 else v
    return [len(addrs), sgn(sum(addrs)), sgn(sum(a * a for a in addrs))]


def diff(a, b):
    return None if a is None or b is None else round(a - b, 3)


def clocks():
    try:
        import subprocess
        return subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        return f"n/a ({ex})"


def main():
    import numpy as np
    clk = clocks()
    md5s = {n: C.md5(os.path.join(HERE, n)) for n in ("v3p_stream.py", "v3p_run.py")}
    log(f"V3P_START local={C.LOCAL} gpu/clocks: {clk} rounds={ROUNDS} shapes={SHAPES} E={E} md5 {md5s}")
    mod = C.load(S.STP, "r2s")
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    ns = int(os.environ.get("V3P_NS", "1")) if C.LOCAL else mod.MAIN_NS   # local: 1 (sm_120 smem); V3P_NS=2 = ring-wrap selftest (no V3s then)
    global ARMS, STAMPED
    if ns not in (1, 3):
        ARMS, STAMPED = [a for a in ARMS if a != "V3s"], [a for a in STAMPED if a != "V3s"]
    log(f"V3P_PREPARED grid={G} sfx={sfx} ring={ns}")
    builds = []
    for M in SHAPES:
        t = S.probe_defines(mod, M, sfx)["T"]
        if t not in builds:
            builds.append(t)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(mod._ext, builds))
    s0 = S.stp_stream.ext()
    s1 = v3p_stream.ext()
    fps = v3p_stream.fp_stream.ext()
    log(f"V3P_BUILT {len(builds)} trace builds + 3 stream kernels")
    dbg_t = torch.zeros(G + G * C.FPT_CAP, dtype=torch.int64, device=dev)
    flush = torch.ones(64 * 1024, 1024, device=dev)   # 256 MB, READ by torch.sum (no dirty lines)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks": clk, "clocks_after_case": {}, "grid": G, "rounds": ROUNDS, "E": E, "local": C.LOCAL, "tag": TAG, "md5": md5s,
           "flush": "read-only torch.sum 256 MB", "cases": {}}
    cta = {}
    cnt_e = state["cnt"]
    tens = [state["w"][i] for i in (10, 11, 8, 9)] + ([state["w"][12], state["w"][13]] if len(state["w"]) > 13 else [])
    spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size(), t.numel() * t.element_size() // cnt_e) for t in tens]

    def expert_of(a):
        for lo, hi, per in spans:
            if lo <= a < hi:
                return (a - lo) // per
        raise AssertionError(f"address {a:#x} outside the weight tensors")
    for bs in SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        d = S.probe_defines(mod, bs, sfx)
        et = mod._ext(d["T"])
        dbg_t.zero_()
        out_t = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        et.okc_run(state["w"], list(state["scratch"]) + [dbg_t], x, ids, tw, out_t, state["lo"], state["cnt"], G)
        torch.cuda.synchronize()
        cnt = dbg_t[:G].cpu().tolist()
        assert max(cnt) <= C.FPT_CAP
        tab = dbg_t[G:].view(G, C.FPT_CAP).cpu()
        lists = [tab[b, :cnt[b]].tolist() for b in range(G)]
        ok_t, _ = C.reference.check_implementation(data, out_t, weights)
        wA = [state["w"][10], state["w"][8]] + ([state["w"][12]] if len(state["w"]) > 13 else [])
        isA = lambda a: any(t.data_ptr() <= a < t.data_ptr() + t.numel() * t.element_size() for t in wA)  # noqa: E731
        nA = []
        for l in lists:
            k = sum(1 for a in l if isA(a))
            assert all(isA(a) for a in l[:k]) and not any(isA(a) for a in l[k:]), "A and B units interleave"
            nA.append(k)
        l2h = 0 if "-DOKC_L2H=0" in d["V1n"] else 1
        orig = sorted(a for l in lists for a in l)
        tabs = {}
        for mode in ("off", "job", "phase"):
            static, meta, flat, stats = v3p_stream.build_pools(lists, nA, expert_of, mode, E)
            t_, s_ = v3p_stream.pack_table(static, meta, dev)
            pt = torch.tensor(flat, dtype=torch.int64, device=dev)
            assert sorted([a for l in static for a in l] + [flat[j * v3p_stream.PSTRIDE + 2 + q] for j in range(len(flat) // v3p_stream.PSTRIDE)
                            for q in range(flat[j * v3p_stream.PSTRIDE])]) == orig, f"{mode}: static + pool != trace"
            tabs[mode] = (t_, s_, pt, stats, [len(s) for s in static], meta)
        t3, s3 = v3p_stream.fp_stream.table(lists, dev)
        nA_t = torch.tensor(nA, dtype=torch.int32, device=dev)
        st = {"bs": bs, "build": " ".join(d["V1n"]), "units": len(orig), "trace_ref_ok": bool(ok_t), "l2h": l2h, "ring": ns,
              "units_per_cta_min_med_max": [min(map(len, lists)), statistics.median(map(len, lists)), max(map(len, lists))],
              "A_units_per_cta_min_med_max": [min(nA), statistics.median(nA), max(nA)],
              "pool_job": tabs["job"][3], "pool_phase": tabs["phase"][3],
              "static_units_per_cta_max_job": max(tabs["job"][4])}
        log(f"V3P_TRACE bs{bs}: " + json.dumps(st))
        sink = torch.zeros(G * 4, dtype=torch.int32, device=dev)
        none64 = torch.zeros(G * W, dtype=torch.int64, device=dev)
        dbg = {a: torch.zeros(G * W, dtype=torch.int64, device=dev) for a in STAMPED}
        ulog = {a: torch.zeros(G * v3p_stream.ULOG, dtype=torch.int64, device=dev) for a in ULOGARMS}
        none_ul = torch.zeros(G * v3p_stream.ULOG, dtype=torch.int64, device=dev)
        ctr = {m: torch.zeros(4096, dtype=torch.int32, device=dev) for m in ("off", "job", "phase")}  # arms of one mode share it (replays never overlap; the kernel self-resets it)

        def mine(a):
            mode, stv = ARM_KERNEL[a]
            t_, s_, pt = tabs[mode][:3]
            c = ctr[mode]
            stp, ul = (dbg[a] if stv else none64), (ulog[a] if stv == 1 else none_ul)
            return lambda: s1.v3p_run(t_, s_, sink, stp, ul, pt, v3p_stream.PSTRIDE, c, G, ns, l2h, stv)
        fns = {
            "V3": lambda: fps.fp_stream_run(t3, s3, sink, G, ns, l2h),
            **({"V3s": lambda: s0.stp_stream_run(t3, s3, sink, dbg["V3s"], nA_t, G, ns, l2h, 1)} if "V3s" in ARMS else {}),
            **{a: mine(a) for a in ARM_KERNEL},
        }
        def guarded(a, launch, what):
            """run one launch of arm a and poll for its completion with a HANG_S deadline: a hang (NS = 3 ring and the 132-CTA grid have never executed)
            costs the build time + HANG_S, not the whole slot. v3p_jobs.sh skips process 2 on exit code 3."""
            ev = torch.cuda.Event()
            launch()
            ev.record()
            dl = time.time() + HANG_S
            while not ev.query() or (C.LOCAL and os.environ.get("V3P_TEST_HANG")):   # (V3P_TEST_HANG: local test of this path only)
                if time.time() > dl:
                    print(f"V3P_INVALID hang {a} bs{bs}: {what} not finished after {HANG_S:g} s", flush=True)
                    os._exit(3)
                time.sleep(0.001)
            torch.cuda.synchronize()
            if a in ARM_KERNEL:
                ctr[ARM_KERNEL[a][0]].zero_()   # warm-up launches are not part of the checks (the per-replay checks below start from a zeroed counter set)
        for a in ARMS:                       # eagerly BEFORE the graph build (S.graph warms up and captures with unguarded syncs)
            guarded(a, fns[a], "eager warm-up launch")
        graphs = {a: S.graph(fns[a]) for a in ARMS}
        assert set(graphs) == set(ARMS)
        for a in ARMS:
            guarded(a, graphs[a].replay, "graph warm-up replay")
        log(f"V3P_WARMUP_OK bs{bs}: {len(ARMS)} arms, one replay each finished")
        hist = {a: torch.zeros((ROUNDS, G * W), dtype=torch.int64, device=dev) for a in STAMPED}
        chk = {a: torch.zeros((ROUNDS, 3), dtype=torch.int64, device=dev) for a in ULOGARMS}
        sinkh = {a: torch.zeros((ROUNDS, G * 4), dtype=torch.int32, device=dev) for a in ARMS}   # sink of every replay: XOR over CTAs == the V3 constant
        cpre = {a: torch.zeros(ROUNDS, dtype=torch.int64, device=dev) for a in ARM_KERNEL}       # sum |ctr| before / after every replay of the arm's counter set
        cpost = {a: torch.zeros(ROUNDS, dtype=torch.int64, device=dev) for a in ARM_KERNEL}
        cons = {a: torch.zeros(ROUNDS, dtype=torch.int64, device=dev) for a in ARM_KERNEL}       # units consumed per replay (ctr[CNT0 + b], every ST mode incl. P / Q0)
        times = {a: [] for a in ARMS}
        corrupt = os.environ.get("V3P_CORRUPT") if C.LOCAL else None
        for r in range(ROUNDS):
            if corrupt and r >= 5:   # local mutation test: a counter disturbed between replays must be caught as INVALID (1: job counter, 2: phase counter)
                ctr["job" if corrupt == "1" else "phase"][0] += 1
            order = ARMS[r % len(ARMS):] + ARMS[:r % len(ARMS)]
            for a in order:
                if a in dbg:
                    dbg[a].zero_()
                if a in ulog:
                    ulog[a].zero_()
                if a in ARM_KERNEL:   # before the flush (the flush evicts the counter line again): the claim latency stays cold
                    cpre[a][r] = ctr[ARM_KERNEL[a][0]][:CNT0].abs().sum()
                torch.sum(flush, dim=0, out=fsink)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                graphs[a].replay()
                e1.record()
                torch.cuda.synchronize()
                times[a].append(e0.elapsed_time(e1) * 1000.0)
                sinkh[a][r].copy_(sink)
                if a in ARM_KERNEL:
                    cpost[a][r] = ctr[ARM_KERNEL[a][0]][:CNT0].abs().sum()
                    cons[a][r] = ctr[ARM_KERNEL[a][0]][CNT0:CNT0 + G].sum()
                if a in dbg:
                    hist[a][r].copy_(dbg[a])
                if a in chk:   # count / sum / sum of squares of the issued-address log (int64 wraps mod 2^64), device side
                    u_ = ulog[a]
                    chk[a][r, 0] = (u_ != 0).sum()
                    chk[a][r, 1] = u_.sum()
                    chk[a][r, 2] = (u_ * u_).sum()
        torch.cuda.synchronize()
        # (1) units consumed, EVERY replay of EVERY v3p-kernel arm incl. the unstamped P / Q0 (one 4 B store per CTA in all ST modes): the sum over
        #     CTAs must equal the trace's unit count. A lost or doubled pool unit changes it.
        cons_bad = {a: int((cons[a].cpu() != len(orig)).sum()) for a in ARM_KERNEL}
        # (1b) sink content: the consumer reads ONE 16 B slice per unit, chosen by the unit's position i in the CTA's stream, so the sink XOR is only
        #     invariant when no unit changes position: the pool-OFF arms (Q0, Q0s) and V3s must reproduce V3's sink on every replay; a pooled arm
        #     legitimately differs (a stolen unit lands at another i), so it is not compared.
        sx = {a: np.bitwise_xor.reduce(sinkh[a].cpu().numpy().reshape(ROUNDS, G, 4), axis=1) for a in ARMS}   # ROUNDS x 4
        ref_x = sx["V3"][0]
        sink_bad = {a: int((sx[a] != ref_x[None, :]).any(axis=1).sum()) for a in ("V3", "V3s", "Q0", "Q0s") if a in sx}
        # (2) counters: sum |ctr| must be 0 before AND after every replay of every pool arm (before: nothing disturbed it since the last reset;
        #     after: the in-kernel reset ran). The counter self-heals, so the end-of-run value alone says almost nothing.
        ctr_bad = {a: {"pre": int((cpre[a].cpu() != 0).sum()), "post": int((cpost[a].cpu() != 0).sum())} for a in ARM_KERNEL}
        # (3) the ulog (Pc / Xc, ST=1): issued addresses == the trace (multiset), exact on the last replay, by (count, sum, sum of squares) on every replay
        eq = {}
        refck = checksum_ref(orig)
        for a in ULOGARMS:
            ul = ulog[a].view(G, v3p_stream.ULOG).cpu()
            n_ = hist[a][-1].view(G, W)[:, 23].cpu().tolist()
            got = sorted(int(v) for b in range(G) for v in ul[b, :n_[b]].tolist())
            ck = chk[a].cpu().tolist()
            bad = sum(1 for c_ in ck if c_ != refck)
            stolen = sum(len(set(ul[b, :n_[b]].tolist()) - set(lists[b])) for b in range(G))
            eq[a] = {"issued_eq_trace": got == orig, "units": len(got), "every_replay_checksum_ok": bad == 0,
                     "replays_checksum_bad": bad, "units_taken_from_other_CTA_last_replay": stolen}
        eq["sink_xor_ref"] = [int(v) for v in ref_x]
        eq["sink_xor_bad_replays"] = sink_bad
        eq["units_consumed_bad_replays"] = cons_bad
        eq["ctr_nonzero_replays"] = ctr_bad
        eq["ctr_reset_end"] = {m: bool((c[:CNT0] == 0).all().item()) for m, c in ctr.items()}
        eq["ok"] = (all(eq[a]["issued_eq_trace"] and eq[a]["every_replay_checksum_ok"] for a in ULOGARMS)
                    and not any(sink_bad.values()) and not any(cons_bad.values()) and not any(v["pre"] or v["post"] for v in ctr_bad.values())
                    and all(eq["ctr_reset_end"].values()) and any(ref_x))
        st["equivalence"] = eq
        row = {"stats": st, "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "iqr_us": {a: round(S.q(v, 2) - S.q(v, 0), 3) for a, v in times.items()}}
        pr = {"V3-P": ("V3", "P"), "V3-Q0": ("V3", "Q0"), "Q0-P": ("Q0", "P"), "Pc-Ps (ulog cost)": ("Pc", "Ps")}
        row["paired_event_diff_us"] = {}
        for k, (a, b) in pr.items():
            dd = [x_ - y_ for x_, y_ in zip(times[a], times[b])]
            row["paired_event_diff_us"][k] = [round(statistics.median(dd), 3), round(S.q(dd, 0), 3), round(S.q(dd, 2), 3), round(statistics.mean(dd), 3)]   # median, p25, p75, MEAN (events can be coarse)
        row["stamps"] = {}
        mj = np.array(tabs["job"][5]).reshape(G, 3)
        pmask = {"Ps": [mj[:, 1] >= 0, mj[:, 2] >= 0], "Pc": [mj[:, 1] >= 0, mj[:, 2] >= 0], "Xs": [np.ones(G, bool), np.ones(G, bool)],
                 "Xc": [np.ones(G, bool), np.ones(G, bool)]}
        hs = {}
        for a in STAMPED:
            h = hist[a].view(ROUNDS, G, W).cpu().numpy()
            hs[a] = h
            row["stamps"][a] = metrics(h, a in ("Ps", "Xs", "Pc", "Xc"), pmask.get(a))
            cta[f"{a}_bs{bs}"] = h[:, :, list(SLOTS)]
        sm_ = row["stamps"]
        v3s = sm_.get("V3s", {})
        row["exit_max_diff_us"] = {"V3s-Ps (DECISION)": diff(v3s.get("exit_max"), sm_["Ps"]["exit_max"]),
                                   "Q0s-Ps (pool, structure held)": diff(sm_["Q0s"]["exit_max"], sm_["Ps"]["exit_max"]),
                                   "V3s-Q0s (structure confound)": diff(v3s.get("exit_max"), sm_["Q0s"]["exit_max"]),
                                   "V3s-Xs (cross-job rider)": diff(v3s.get("exit_max"), sm_["Xs"]["exit_max"])}
        row["exit_median_diff_us"] = {"V3s-Ps": diff(v3s.get("exit_median"), sm_["Ps"]["exit_median"]),
                                      "Q0s-Ps": diff(sm_["Q0s"]["exit_median"], sm_["Ps"]["exit_median"])}
        # paired per-replay exit_max differences (same round): median AND mean, beside the pre-registered difference of medians
        ser = {a: exit_series(hs[a]) for a in STAMPED}
        row["paired_exit_max_us"] = {"V3s-Ps": paired(ser["V3s"], ser["Ps"]) if "V3s" in ser else None, "Q0s-Ps": paired(ser["Q0s"], ser["Ps"]),
                                     "V3s-Q0s": paired(ser["V3s"], ser["Q0s"]) if "V3s" in ser else None}
        # where the time MOVED ("time moved, not removed"): X - Y, positive = Y is earlier / smaller
        mkeys = ("exit_max", "exit_median", "exit_mean", "last_b_spread", "last_a_spread", "first_a_median", "last_a_median", "last_b_median",
                 "last_b_max", "exit_minus_last_b_max")
        mv = {}
        for nm, (x_, y_) in (("V3s-Ps", ("V3s", "Ps")), ("Q0s-Ps", ("Q0s", "Ps"))):
            if x_ in sm_:
                mv[nm] = {k: diff(sm_[x_].get(k), sm_[y_].get(k)) for k in mkeys}
        mv["Ps_pool"] = {k: sm_["Ps"].get(k) for k in ("pool_a_phase_median", "pool_b_phase_median", "pool_b_after_last_b_median",
                                                      "fail_claim_rtt_a_median", "fail_claim_rtt_b_median", "fail_claim_early_a", "fail_claim_early_b")}
        d_ = mv.get("V3s-Ps", {}) or {}
        if d_.get("exit_max") is not None and d_.get("exit_median") is not None:
            mv["hint"] = ("exit_max earlier AND exit_median / mean later: the time MOVED onto the median CTAs, not removed"
                          if d_["exit_max"] > 0.2 and (d_["exit_median"] < -0.2 or (d_.get("exit_mean") or 0) < -0.2) else
                          "no max-earlier / median-later signature at the 0.2 us level (read the numbers)")
        row["time_moved_us"] = mv
        res["cases"][f"bs{bs}"] = row
        res["clocks_after_case"][f"bs{bs}"] = clocks()
        log(f"V3P_CLOCKS after bs{bs}: {res['clocks_after_case'][f'bs{bs}']}  (same-run ratios only; the box runs a flat 1830 MHz)")
        log(f"V3P_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "iqr_us", "paired_event_diff_us", "exit_max_diff_us", "paired_exit_max_us")}))
        log(f"V3P_MOVED bs{bs}: " + json.dumps(row["time_moved_us"]))
        log(f"V3P_STAMPS bs{bs}: " + json.dumps(row["stamps"]))
        log(f"V3P_EQUIV bs{bs}: " + json.dumps(eq))
        del graphs
        torch.cuda.empty_cache()
        res["decision"] = decide(res)
        res["elapsed_s"] = round(time.time() - T0, 1)
        json.dump(res, open(os.path.join(OUT, f"v3p_{TAG}.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(OUT, f"v3p_cta_{TAG}.npz"), slots=np.array(SLOTS), **cta)
    print("V3P_DECISION " + json.dumps(res["decision"]), flush=True)
    log(f"V3P_DONE {OUT} ({'LOCAL sm_120: iteration only, NOT evidence' if C.LOCAL else 'H200'})")


def decide(res):
    """one process. Pre-registered: GO if V3s-Ps (exit_max, median over replays of the per-replay max over CTAs) >= GO_BS16 at bs16
    AND >= GO_BS8 at bs8; FAIL if <= FAIL_BS16 at bs16; else INCONCLUSIVE. INVALID if any check fails (listed in 'invalid'):
    reference / equivalence (every replay), counters reset, a missing stamp in any replay, units consumed or pool claims off,
    a required arm missing, a non-finite difference."""
    bad = []
    for name in ("bs8", "bs16"):
        c = res["cases"].get(name)
        if c is None:
            bad.append(f"{name}: missing")
            continue
        st_, sm_ = c["stats"], c["stamps"]
        if not st_["trace_ref_ok"]:
            bad.append(f"{name}: trace build output != reference")
        if not st_["equivalence"]["ok"]:
            bad.append(f"{name}: equivalence {json.dumps(st_['equivalence'])}")
        for a, m in sm_.items():
            if m["replays_with_all_stamps"] != m["replays"]:
                bad.append(f"{name}/{a}: stamps complete in {m['replays_with_all_stamps']}/{m['replays']} replays")
        for a, pk in (("Q0s", None), ("Ps", "pool_job"), ("Xs", "pool_phase"), ("Pc", "pool_job"), ("Xc", "pool_phase")):
            if a not in sm_:
                bad.append(f"{name}: arm {a} missing")
                continue
            if sm_[a]["units_consumed_per_replay"] != [st_["units"]]:
                bad.append(f"{name}/{a}: units consumed {sm_[a]['units_consumed_per_replay']} != {st_['units']}")
            want = st_[pk]["pooled_units"] if pk else 0
            if sm_[a]["pool_claims_total_per_replay_set"] != [want]:
                bad.append(f"{name}/{a}: pool claims per replay {sm_[a]['pool_claims_total_per_replay_set']} != {want}")
        if "V3s" not in sm_:
            bad.append(f"{name}: arm V3s missing")
    c16, c8 = res["cases"].get("bs16"), res["cases"].get("bs8")

    def pm(c):   # paired per-replay MEAN of V3s - Ps exit_max, printed beside the (median-based) decision quantity; never decides
        return (((c or {}).get("paired_exit_max_us") or {}).get("V3s-Ps") or {}).get("mean")

    def g(c, k="V3s-Ps (DECISION)"):
        v = c["exit_max_diff_us"][k] if c else None
        return None if v is None or v != v else v
    d16, d8 = g(c16), g(c8)
    if (d16 is None or d8 is None) and not bad:
        bad.append("decision difference not finite")
    if bad:
        dec = "INVALID"
    elif d16 >= GO_BS16 and d8 >= GO_BS8:
        dec = "GO"
    elif d16 <= FAIL_BS16:
        dec = "FAIL"
    else:
        dec = "INCONCLUSIVE"
    q16, q8 = g(c16, "Q0s-Ps (pool, structure held)"), g(c8, "Q0s-Ps (pool, structure held)")
    cf = None
    fail_class = None
    if not bad:
        v16, v8 = g(c16, "V3s-Q0s (structure confound)"), g(c8, "V3s-Q0s (structure confound)")
        qgo = q16 >= GO_BS16 and q8 >= GO_BS8
        cf = {"V3s_minus_Q0s_bs16": v16, "V3s_minus_Q0s_bs8": v8, "Q0s_minus_Ps_bs16": q16, "Q0s_minus_Ps_bs8": q8,
              "structure_held_would_be_GO": qgo,
              "flag": ("STRUCTURE-CONFOUNDED: the decision (V3s-Ps) and the structure-held pool effect (Q0s-Ps) are on different sides of GO, "
                       "or the kernel change alone moves exit_max by > 0.3 us; the pre-registered decision stands, read both")
              if (qgo != (dec == "GO")) or abs(v16) > 0.3 or abs(v8) > 0.3 else "none"}
        if dec == "FAIL":   # pre-registered reading (README): what a FAIL closes
            if qgo:
                fail_class = ("IMPLEMENTATION_FAIL: FAIL + confound flag + Q0s-Ps meets the GO bar; closes only this implementation, "
                              "next step = remove the kernel-structure overhead (KB rule 5)")
            elif q16 <= FAIL_BS16:
                fail_class = "FEED_SIDE_FAIL: V3s-Ps and the structure-held Q0s-Ps (bs16) are both <= the FAIL bar"
            else:
                fail_class = "FAIL_UNCLASSIFIED: Q0s-Ps is between the FAIL and the GO bar, read both numbers"
    return {"decision": dec, "invalid": bad, "V3_minus_V3p_exit_max_bs16": d16, "V3_minus_V3p_exit_max_bs8": d8, "confound": cf,
            "fail_class": fail_class, "paired_mean_V3s_minus_Ps_bs16": pm(c16), "paired_mean_V3s_minus_Ps_bs8": pm(c8),
            "rule": f"GO if bs16 >= {GO_BS16} and bs8 >= {GO_BS8} us (V3s-Ps exit_max) in both processes; FAIL if bs16 <= {FAIL_BS16} in either; "
                    f"box stamps tick {TICK} us -> effective GO >= {GO_BS16 + 0.04} / {GO_BS8 + 0.112}, FAIL <= {FAIL_BS16 - 0.072}"}


def agree():
    import glob
    fs = sorted(glob.glob(os.path.join(OUT, "v3p_h200_p[0-9].json" if not C.LOCAL else "v3p_local*.json")))
    rs = [json.load(open(f)) for f in fs]
    dec = [r["decision"]["decision"] for r in rs]
    need = 1 if C.LOCAL else 2
    if len(rs) < need or any(set(r["cases"]) != {"bs8", "bs16"} for r in rs):
        final = "INCOMPLETE"
    elif any(x == "INVALID" for x in dec):
        final = "INVALID"
    elif all(x == "GO" for x in dec):
        final = "GO"
    elif any(x == "FAIL" for x in dec):
        final = "FAIL"
    else:
        final = "INCONCLUSIVE"
    line = (f"V3P_AGREE {final} per process {dec} [bs16, bs8] V3-V3p exit_max us (median) " +
            json.dumps([[r["decision"]["V3_minus_V3p_exit_max_bs16"], r["decision"]["V3_minus_V3p_exit_max_bs8"]] for r in rs]) +
            " paired MEAN " + json.dumps([[r["decision"].get("paired_mean_V3s_minus_Ps_bs16"), r["decision"].get("paired_mean_V3s_minus_Ps_bs8")] for r in rs]) +
            " structure-held Q0s-Ps " + json.dumps([[(r["decision"].get("confound") or {}).get("Q0s_minus_Ps_bs16"),
                                                      (r["decision"].get("confound") or {}).get("Q0s_minus_Ps_bs8")] for r in rs]))
    print(line, flush=True)
    for i, r in enumerate(rs):
        for b in r["decision"].get("invalid", []):
            print(f"V3P_INVALID p{i + 1}: {b}", flush=True)
        cf = r["decision"].get("confound")
        if cf and cf["flag"] != "none":
            print(f"V3P_CONFOUND p{i + 1}: {cf['flag']}", flush=True)
        if r["decision"].get("fail_class"):
            print(f"V3P_FAIL_CLASS p{i + 1}: {r['decision']['fail_class']}", flush=True)
    open(os.path.join(OUT, "v3p_agree.txt"), "w").write(line + "\n")
    return 0 if final not in ("INCOMPLETE", "INVALID") else 1


if __name__ == "__main__":
    if "--agree" in sys.argv:
        sys.exit(agree())
    main()
