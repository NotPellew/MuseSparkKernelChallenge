#!/usr/bin/env python3
"""MoE round 3 (Opus, 2026-10-29): falsifier arms for dev/research/moe_ideas_2026-10-29/Opus.md ideas 1 and 2.
Measurement only. READ-ONLY 256 MB flush (torch.sum) before every timed CUDA-graph replay, interleaved arms (rotating
order every round), the judge's case seeds (fp_common.JUDGE_SEEDS), bs 1 / 8 / 16 = the WS tiny builds TINY / TINY2 / MID.
Outputs h200/results/round3_opus/ (local: problems/moe_w4a16/round3/results_local/).

  arms   r3_c1b.py (make_r3.py) arms, R3_PROC=k tags the process (jobs_r3.sh runs 2 processes):
           V1n   c1b (device code = c1b 832a2eae)                        V1s   V1n + OKC_STP=1 (write-only stamps)
           V1w   IDEA 1: OKC_NW=16 + OKC_SKSM=1 (16 compute warps, skinny-only smem budget)   V1ws  V1w + OKC_STP=1
           V1z   control: OKC_NW=8 + OKC_SKSM=1 (the smem budget alone: separates NW from the L1 / smem carveout)
           V1t   IDEA 2 first read, bs 8 / 16 only: c1b + OKC_UR=1 (TG, existing code)   V1ts  V1t + OKC_STP=1
           (bs1's TINY build already runs TG: no V1t there)
         round 3b (added ~21:45Z, same job):
           V1r   Sonnet idea 2 "release diet": OKC_RELDIET=1 (output checked)   V1rs  V1r + OKC_STP=1
           V1a1 / V1a2 / V1a3  Sonnet idea 3 ablation ladder, bs 8 / 16 only, TIMING ONLY (wrong output by design, never
                 shippable, own scratch, no output check): OKC_ABL = 1 (no A inter stores), 3 (+ no B ybuf stores),
                 7 (+ no ss shuffles + atomic)
           V1d   KernelLab D3 rider: V1s + OKC_STPD=1 (per-B-unit write-only stamps + the job table) -> per-token
                 last-B time (output checked)
         Every arm's output goes through reference.check_implementation; a failure prints R3_REF_FAIL and the run
         exits 1 (data kept). Logged: ptxas REG / STACK / LOCAL of every arm (cuobjdump -res-usage), nvidia-smi clocks at
         start and per shape, the wall-clock window of each timed loop (for jobs_r3.sh's clock sampler), per-CTA stamps
         of V1s / V1ws / V1ts -> r3_cta_<tag>.npz (CTA_T / CTA_D below).
  --decide  IDEA1 and IDEA2 verdicts under the rules below -> decide.txt (also reads ncu3_summary.json, info only).

RULES, registered 2026-10-29 ~21:30Z before any data (IDEA 1 = Opus.md section 2, unchanged; IDEA 2 amended before data,
see the IDEA 2 note):
  IDEA1 (NW=16) GO    paired median (V1w - V1n) <= -2.0 us at bs16 AND <= +0.3 us at bs1 and bs8, in every process (>= 2)
                STOP  paired median (V1w - V1n) > -0.5 us at bs16 in any process
                INCONCLUSIVE otherwise.  INVALID (no GO) if a V1w / V1ws output fails the reference, V1w spills more than
                V1n (LOCAL / STACK), or the SM clock under load was not steady (see CLOCK).
                Reported, not gated: V1z - V1n (smem budget alone), V1w - V1z, the stamped per-unit A / B cadence V1ws vs
                V1s; IDEA3_TRIGGER = verdict != GO AND the V1ws A cadence <= V1s's - 0.04 us / unit at bs16 in every
                process (Opus.md idea 3: NW=16 lowers the cadence but loses elsewhere).
  IDEA2 (TG + staged switches, first read) per process and bs in {8, 16}, from the V1ts / V1s stamps:
                sw_A / sw_B(c)  = (landed[n0+1] - landed[n0-1]) - 2 * cadence(c) of the TG segment switch (slots 21-24),
                                  cadence(c) = the CTA's mean landing interval outside that window
                entry(c)        = first B landed - A done (slot 12 - slot 2): B(G0) spin + inter reload
                a0              = median first-entry spin of V1s at bs1 (TINY already runs TG: a READY job's spin =
                                  one ld.acquire round trip; 0.576 us in 0640), same process
                replay at d = 0.15 us (staged switch): per CTA
                  B done' = B done - (sw_A - d)+ - (entry - d - (spin1 - a0)+)+ - (sw_B - d - (spin2 - a0)+)+
                  (spin1 = first B-entry spin, spin2 = the later B-entry spins: real readiness waits are KEPT),
                end' = max_c (B done' + (barrier arrive - B done)) + barrier + final;  gain = end(V1s) - end'
                GO    gain >= 1.0 us at bs8 AND bs16, AND the V1ts median first-entry spin <= max(0.8, a0 + 0.25) us,
                      in every process (>= 2)
                STOP  gain < 0.5 us at bs8 or bs16, or the V1ts median first-entry spin > 1.5 us, in any process
                INCONCLUSIVE otherwise; INVALID (no GO) on a V1t / V1ts reference failure, missing stamps or an
                unsteady clock. Reported: V1t - V1n (TG as it is today), median sw_A / sw_B / entry / spins, and the
                fluid dynamic-B bound on the replayed V1ts (Opus.md M2, info).
                Note: amended before data vs Opus.md: its "spin <= 0.3 us" would fail a READY job (bs1 TG: 0.576 us
                MEASURED 0640), and its "switch cost >= 0.8 us" is reported instead of gated (the replay gain already
                uses the measured switch costs).
  RELDIET (Sonnet idea 2, rule as Sonnet.md section 2 registered it): credit_lag = per-CTA (helper A-credit stamp 17 -
         A done stamp 2), median CTA, median replay; dcl = credit_lag(V1s) - credit_lag(V1rs); dV = paired median (V1n - V1r)
                GO    dcl >= 0.25 us AND dV >= 0.15 us at bs8 AND bs16, in every process
                FAIL  dcl < 0.10 us at bs8 and at bs16 in every process (the diet does not move the credit)
                INCONCLUSIVE otherwise; INVALID (no GO) on a V1r / V1rs reference failure or an unsteady clock.
                (Info: bs1, B done -> arrive, arrive -> pass, first B-entry spin. The credit stamp sits after the
                fence, so dcl alone can overstate the gain: dV is the guard.)
  ABLATION (Sonnet idea 3 ladder, TIMING ONLY): cut = paired median (V1n - V1a3) (E1 + E2 + E3 together)
                GO    cut >= 1.5 us at bs16 AND >= 0.5 us at bs8, in every process (-> build K1L or Sonnet's option B)
                FAIL  cut < 0.5 us at bs16 in any process (the helper's epilogue memory ops are not the coupling)
                INCONCLUSIVE otherwise. Increments reported: E1 = V1a1 - V1n, E2 = V1a2 - V1a1, E3 = V1a3 - V1a2.
                Read against round 2c's H-HMIO INCONCLUSIVE (+16 LDS.128 per unit on the helper: +0.6 us at bs16 vs
                a matched FMA control): a GO here points at the helper's global stores / atomics, not at LDS.
  D3     (KernelLab rider, info only): per token, the last B-unit epilogue stamp over its local pairs' jobs; per shape
         the median over replays of max / min over tokens, the barrier pass, the last exit, and the early-combine bound
         pass - max_t last_B(t) - 0.5 us (flag latency, ESTIMATE).
  CLOCK  steady = SM clock samples inside the timed windows (jobs_r3.sh: nvidia-smi every 200 ms): median >= 1700 MHz
         and min >= median - 60 MHz (the box holds ~1830 MHz under load; 1980 is not required).
  PRECEDENCE (round 3b fix after Kimi's review, 2026-10-29 ~22:10Z, still before any data): in EVERY section (IDEA1,
         IDEA2, RELDIET, ABLATION, D3) INVALID overrides GO / STOP / FAIL / INCONCLUSIVE. INVALID = a reference failure of
         the baseline V1n or of an output-checked arm the section uses, missing stamps of a stamped arm it uses, a failed
         unit validation (IDEA1: res-usage missing or V1w spills; IDEA2: TG segment windows in < 50 % of the CTAs or a
         non-finite a0 / gain; RELDIET: credit stamps missing; D3: < 90 % of the replays decoded), or an unsteady or missing
         clock record (earlier "no GO"; now INVALID). Then missing data (< 2 processes, absent values) = INCONCLUSIVE.
         Only then GO, then STOP / FAIL. test_decide.py covers each section with bad data + a would-be STOP / FAIL.

  box:   R3_PROC=k python3 -u problems/moe_w4a16/round3/r3_run.py arms      (jobs_r3.sh arms)
  local: dev/gpurun timeout 2700 .venv-judge/bin/python problems/moe_w4a16/round3/r3_run.py arms --local
"""
import datetime
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "round2"))
import stp_run as S  # noqa: E402  (fp_common env + loader as C, graph(), replay_metrics(), summarize(), q())
import r2b_run as B  # noqa: E402  (res_usage(), env_info())
C = S.C

PROBE = os.path.join(HERE, "r3_c1b.py")
PROBE_MD5 = os.environ.get("R3_MD5", "")   # optional pin (jobs_r3.sh passes the md5 it printed)
ROUNDS = int(os.environ.get("R3_ROUNDS", "150" if not C.LOCAL else "6"))
SHAPES = [int(s) for s in os.environ.get("R3_SHAPES", "1,8,16").split(",")]
OUT = os.path.join(C.ROOT, "h200", "results", "round3_opus") if not C.LOCAL else os.path.join(HERE, "results_local")
TAG = ("local" if C.LOCAL else "h200") + (f"_p{os.environ['R3_PROC']}" if os.environ.get("R3_PROC") else "")
W = S.W
STAMPED = ("V1s", "V1ws", "V1ts", "V1rs", "V1d")
ABLATION = ("V1a1", "V1a2", "V1a3")      # timing only: wrong output by design, own scratch, never checked
D3N = 64 * 256 + 131 + 3072              # D3 region after the G * W per-CTA stamps (make_r3.py OKC_STPD layout)
CTA_T = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18, 21, 22, 23, 24, 27)   # times, us from the replay's earliest start
CTA_D = (14, 15, 19, 20, 25, 26, 28, 29, 30, 31)   # 14 / 19 / 20 durations (us); 15, 25, 26, 28-31 counts
# rules (see the docstring)
I1_GO16, I1_MAX18, I1_STOP16, I3_CAD = -2.0, 0.3, -0.5, 0.04
I2_D, I2_GO, I2_STOP, I2_SPIN_GO, I2_SPIN_A0, I2_SPIN_STOP = 0.15, 1.0, 0.5, 0.8, 0.25, 1.5
RD_CL_GO, RD_DV_GO, RD_CL_FAIL = 0.25, 0.15, 0.10
AB_GO16, AB_GO8, AB_FAIL16 = 1.5, 0.5, 0.5
D3_FLAG = 0.5
CLK_MIN_MED, CLK_SPREAD = 1700.0, 60.0
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def arm_defs(mod, M, sfx):
    b = C.base_defines(mod, M, sfx)
    assert "-DOKC_WGS=1" not in b and b.count("-DOKC_NW=8") == 1, b
    nw16 = tuple("-DOKC_NW=16" if x == "-DOKC_NW=8" else x for x in b) + ("-DOKC_SKSM=1",)   # = r3_nw16.py's tuples
    st, sf = ("-DOKC_STP=1",), tuple(sfx)
    d = {"V1n": b + sf, "V1s": b + st + sf, "V1w": nw16 + sf, "V1ws": nw16 + st + sf, "V1z": b + ("-DOKC_SKSM=1",) + sf}
    if "-DOKC_UR=1" not in b:   # TG arm at bs 8 / 16 (= r3_tg.py's tuples)
        tg = b + ("-DOKC_UR=1",)
        d["V1t"], d["V1ts"] = tg + sf, tg + st + sf
    rel = b + ("-DOKC_RELDIET=1",)   # round 3b (= r3_rel.py's tuples)
    d["V1r"], d["V1rs"] = rel + sf, rel + st + sf
    if M > 4:   # ablation ladder at bs 8 / 16 only (Sonnet's rule)
        for k, m in (("V1a1", 1), ("V1a2", 3), ("V1a3", 7)):
            d[k] = b + (f"-DOKC_ABL={m}",) + sf
    d["V1d"] = b + st + ("-DOKC_STPD=1",) + sf
    return d


def all_builds(mod, sfx, shapes):
    out = []
    for M in shapes:
        for d in arm_defs(mod, M, sfx).values():
            if d not in out:
                out.append(d)
    return out


def cta_dump(h):
    """ROUNDS x G x 32 int64 stamps -> ROUNDS x G x (len(CTA_T) + len(CTA_D)) float32 (times in us from the replay's
    earliest CTA start, NaN = missing; durations 14 / 19 / 20 in us, counts raw, 0 = missing or zero)."""
    import numpy as np
    h = h.astype(np.float64)
    st = h[:, :, 0]
    t0 = np.where(st > 0, st, np.inf).min(axis=1)
    tm = h[:, :, list(CTA_T)]
    tm = np.where(tm > 0, (tm - t0[:, None, None]) / 1000.0, np.nan)
    du = h[:, :, list(CTA_D)].copy()
    for k, s in enumerate(CTA_D):
        if s in (14, 19, 20):
            du[:, :, k] /= 1000.0
    return np.concatenate([tm, du], axis=2).astype(np.float32)


def run_arms():
    import torch
    md5 = C.md5(PROBE)
    clk = B.env_info()
    log(f"R3_START local={C.LOCAL} {clk} rounds={ROUNDS} shapes={SHAPES} r3_c1b {md5[:8]}")
    if PROBE_MD5:
        assert md5.startswith(PROBE_MD5), f"r3_c1b.py md5 {md5} != pinned {PROBE_MD5}"
    mod = C.load(PROBE, "r3p")
    dev = torch.device("cuda")
    full = C.reference.generate_weights(C.reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()} if C.LOCAL else full
    if C.LOCAL:  # the 16 GB local card: keep only the 32 local experts (the full 256-expert set is ~7 GB)
        del full
        torch.cuda.empty_cache()
    state = mod.prepare(weights)
    G, sfx = state["grid"], state.get("sfx", ())
    log(f"R3_PREPARED grid={G} sfx={sfx} gpu_mem_alloc_GiB={torch.cuda.memory_allocated() / 2**30:.2f} "
        f"reserved_GiB={torch.cuda.memory_reserved() / 2**30:.2f}")
    builds = all_builds(mod, sfx, SHAPES)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 if C.LOCAL else 4) as ex:
        list(ex.map(mod._ext, builds))
    res_use = {f"bs{M}_{a}": B.res_usage(mod._ext(d)) for M in SHAPES for a, d in arm_defs(mod, M, sfx).items()}
    log(f"R3_BUILT {len(builds)} builds grid={G} sfx={sfx}")
    log("R3_RESUSAGE " + json.dumps(res_use))
    if any(v is None for v in res_use.values()):
        log("R3_RESUSAGE_MISSING (cuobjdump unavailable for some arms; the spill check will be INVALID)")
    dbg = {a: torch.zeros(G * W + (D3N if a == "V1d" else 0), dtype=torch.int64, device=dev) for a in STAMPED}
    scr_abl = mod._make_scratch(dev)   # the ablation arms skip stores: their own scratch
    flush = torch.ones(64 * 1024, 1024, device=dev)   # 256 MB, READ by torch.sum (vj_ab.py's flush: no dirty lines)
    fsink = torch.empty(1024, device=dev)
    os.makedirs(OUT, exist_ok=True)
    res = {"clocks_start": clk, "grid": G, "rounds": ROUNDS, "local": C.LOCAL, "tag": TAG, "r3_c1b_md5": md5,
           "utc_offset_s": time.localtime().tm_gmtoff,   # nvidia-smi timestamps are box-local time
           "flush": "read-only torch.sum 256 MB", "res_usage": res_use, "cases": {}, "ref_fail": [], "stamp_missing": []}
    cta = {}
    for bs in SHAPES:
        data = C.judge_case(bs)
        x, ids, tw = C.run_args(data)
        d = arm_defs(mod, bs, sfx)
        arms = list(d)
        e = {a: mod._ext(d[a]) for a in arms}
        outs = {a: torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev) for a in arms}
        scr = {a: (list(scr_abl) if a in ABLATION else list(state["scratch"])) + ([dbg[a]] if a in dbg else []) for a in arms}
        fns = {a: (lambda a=a: e[a].okc_run(state["w"], scr[a], x, ids, tw, outs[a], state["lo"], state["cnt"], G)) for a in arms}
        graphs = {a: S.graph(fns[a]) for a in arms}
        st = {"bs": bs, "build_V1n": " ".join(d["V1n"]), "arms": arms}
        for a in arms:
            if a in ABLATION:
                st[f"{a}_ref_ok"] = "timing-only (not checked)"
                continue
            ok, msg = C.reference.check_implementation(data, outs[a], weights)
            st[f"{a}_ref_ok"] = bool(ok)
            if not ok:
                res["ref_fail"].append(f"bs{bs} {a}: {msg}")
                log(f"R3_REF_FAIL {a} bs{bs}: {msg}")
        hist = {a: torch.zeros((ROUNDS, dbg[a].numel()), dtype=torch.int64, device=dev) for a in arms if a in dbg}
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
        clk_bs = B.env_info()
        row = {"stats": st, "timed_window_epoch": [win0, win1], "clocks_after": clk_bs,
               "median_us": {a: round(statistics.median(v), 3) for a, v in times.items()},
               "iqr_us": {a: round(S.q(v, 2) - S.q(v, 0), 3) for a, v in times.items()}, "paired_diff_us": {}}
        for a_, b_ in (("V1w", "V1n"), ("V1z", "V1n"), ("V1w", "V1z"), ("V1s", "V1n"), ("V1ws", "V1w"), ("V1t", "V1n"),
                       ("V1ts", "V1t"), ("V1ts", "V1s"), ("V1r", "V1n"), ("V1rs", "V1s"), ("V1a1", "V1n"), ("V1a2", "V1a1"),
                       ("V1a3", "V1a2"), ("V1a3", "V1n"), ("V1d", "V1s")):
            if a_ in times and b_ in times:
                dd = [p - q for p, q in zip(times[a_], times[b_])]
                row["paired_diff_us"][f"{a_}-{b_}"] = [round(statistics.median(dd), 3), round(S.q(dd, 0), 3), round(S.q(dd, 2), 3)]
        for a in hist:
            full = hist[a].cpu().numpy()
            if a == "V1d":
                d3 = d3_metrics(full, G, bs)
                cta[f"d3_bs{bs}"] = d3
                row["d3"] = d3_summary(d3, bs)
            arr = full[:, :G * W].reshape(ROUNDS, G, W)
            cta[f"{a}_bs{bs}"] = cta_dump(arr)
            h = arr.tolist()
            per = [S.replay_metrics(h[r_], "c1b") for r_ in range(ROUNDS)]
            row[a] = S.summarize(per)
            row[a]["replays_with_stamps"] = sum(1 for p in per if p)
            if row[a]["replays_with_stamps"] < ROUNDS:
                res["stamp_missing"].append(f"bs{bs} {a}: {row[a]['replays_with_stamps']} / {ROUNDS}")
                log(f"R3_STAMP_MISSING {a} bs{bs}: {row[a]['replays_with_stamps']} / {ROUNDS} replays stamped")
        res["cases"][f"bs{bs}"] = row
        log(f"R3_CASE bs{bs}: " + json.dumps({k: row[k] for k in ("median_us", "paired_diff_us", "clocks_after")}))
        del graphs
        torch.cuda.empty_cache()
        res["elapsed_s"] = round(time.time() - T0, 1)
        json.dump(res, open(os.path.join(OUT, f"r3_{TAG}.json"), "w"), indent=1)
        import numpy as np
        np.savez_compressed(os.path.join(OUT, f"r3_cta_{TAG}.npz"), t_slots=np.array(CTA_T), d_slots=np.array(CTA_D), **cta)
    print("\n| bs | V1n | V1w-V1n (idea 1) | V1z-V1n (smem only) | V1w-V1z | V1t-V1n (TG today) | V1r-V1n (rel. diet) | V1a3-V1n (ablation E1-3) | V1s-V1n (stamps) |", flush=True)
    print("|---|---|---|---|---|---|---|---|---|", flush=True)
    for k, r in res["cases"].items():
        p = r["paired_diff_us"]
        print(f"| {k} | {r['median_us']['V1n']} | {p.get('V1w-V1n')} | {p.get('V1z-V1n')} | {p.get('V1w-V1z')} | "
              f"{p.get('V1t-V1n', '-')} | {p.get('V1r-V1n')} | {p.get('V1a3-V1n', '-')} | {p.get('V1s-V1n')} |", flush=True)
    for k, r in res["cases"].items():
        if r.get("d3"):
            print(f"R3_D3 {k}: " + json.dumps(r["d3"]), flush=True)
    bad = bool(res["ref_fail"] or res["stamp_missing"])
    log(f"R3_DONE {OUT} rc={1 if bad else 0}" + (" (REF FAIL or STAMPS MISSING: see above)" if bad else ""))
    return 1 if bad else 0


def d3_metrics(full, G, M):
    """V1d replays (ROUNDS x (G * W + D3N) int64) -> ROUNDS x (M + 3) float32: per-token last-B time (us from the replay's
    earliest CTA start; NaN = no local pair or a missing unit stamp), then barrier pass (max CTA), last exit, last B overall"""
    import numpy as np
    out = np.full((full.shape[0], M + 3), np.nan, np.float32)
    for r in range(full.shape[0]):
        a = full[r]
        cta = a[:G * W].reshape(G, W)
        st = cta[:, 0][cta[:, 0] > 0]
        if st.size == 0:
            continue
        t0 = st.min()
        U = a[G * W:G * W + 64 * 256].reshape(64, 256)
        rd = a[G * W + 64 * 256:]
        njS, njF, npr = int(rd[0]), int(rd[1]), int(rd[2])
        jS, jC, ent = rd[3:67], rd[67:131], rd[131:131 + min(npr, 3072)]
        tl = np.full(M, -1.0)
        lastb = -1.0
        for j in range(min(njS + njF, 64)):
            u = U[j]
            if (u <= 0).any():
                tl[:] = np.nan   # an unstamped B unit: this replay's per-token values are not usable
                break
            tj = (u.max() - t0) / 1000.0
            lastb = max(lastb, tj)
            for k in range(int(jS[j]), int(jS[j] + jC[j])):
                tok = int(ent[k]) >> 3
                if 0 <= tok < M:
                    tl[tok] = max(tl[tok], tj)
        out[r, :M] = np.where(tl >= 0, tl, np.nan)
        out[r, M] = (cta[:, 4].max() - t0) / 1000.0 if (cta[:, 4] > 0).all() else np.nan
        out[r, M + 1] = (cta[:, 5].max() - t0) / 1000.0 if (cta[:, 5] > 0).all() else np.nan
        out[r, M + 2] = lastb if lastb >= 0 else np.nan
    return out


def d3_summary(d3, M):
    import numpy as np
    tl = d3[:, :M]
    ok = np.isfinite(tl).any(axis=1)
    if not ok.any():
        return {"replays_ok": 0}
    tl = tl[ok]
    med = lambda v: round(float(np.nanmedian(v)), 3)  # noqa: E731
    tmax, tmin = np.nanmax(tl, axis=1), np.nanmin(tl, axis=1)
    pas, ext = d3[ok, M], d3[ok, M + 1]
    return {"replays_ok": int(ok.sum()), "tokens_with_local_pairs": int(np.isfinite(tl[0]).sum()),
            "lastB_max_over_tokens": med(tmax), "lastB_min_over_tokens": med(tmin), "lastB_median_token": med(np.nanmedian(tl, axis=1)),
            "barrier_pass": med(pas), "exit_max": med(ext), "pass_minus_lastB_max": med(pas - tmax),
            "early_combine_bound_us": med(pas - tmax - D3_FLAG), "token_spread": med(tmax - tmin)}


# ------------------------------------------------------------------------------------------------ analysis (numpy)
def _cols(arr):
    """npz array (R x G x K) -> dict slot -> R x G float64"""
    import numpy as np
    a = arr.astype(np.float64)
    out = {s: a[:, :, i] for i, s in enumerate(CTA_T)}
    out.update({s: a[:, :, len(CTA_T) + i] for i, s in enumerate(CTA_D)})
    return out


def end_of(c):
    """median over replays of the in-kernel end (max CTA exit)"""
    import numpy as np
    return float(np.nanmedian(np.nanmax(c[5], axis=1)))


def cadence(c, phase):
    """per-CTA mean landing interval of a phase (A: slots 8 / 9 / 28, B: 12 / 13 / 29), us / unit"""
    import numpy as np
    f, l, n = (c[8], c[9], c[28]) if phase == "A" else (c[12], c[13], c[29])
    return np.where(n > 1, (l - f) / np.maximum(n - 1, 1), np.nan)


def tg_replay(cs, cg, a0, d=I2_D):
    """IDEA 2 replay (docstring): cs = V1s columns, cg = V1ts columns of one process and shape -> dict"""
    import numpy as np
    nA, nB = cg[28], cg[29]

    def sw(f, l, w0, w1, n):
        win = w1 - w0
        out_cad = ((l - f) - win) / np.maximum(n - 3, 1)     # mean interval outside the 2-interval switch window
        s = win - 2.0 * out_cad
        ok = np.isfinite(w0) & np.isfinite(w1) & (n >= 5)
        return np.where(ok, s, np.nan)
    swA = sw(cg[8], cg[9], cg[21], cg[22], nA)
    swB = sw(cg[12], cg[13], cg[23], cg[24], nB)
    entry = cg[12] - cg[2]
    spin1 = cg[11] - cg[10]
    spin2 = np.clip(cg[14] - np.nan_to_num(spin1), 0, None)
    pos = lambda v: np.clip(np.nan_to_num(v), 0, None)  # noqa: E731
    dA = pos(swA - d)
    dE = pos(entry - d - pos(spin1 - a0))
    dB = pos(swB - d - pos(spin2 - a0))
    bd = cg[3] - dA - dE - dB
    aoff = cg[16] - cg[3]
    bar = np.nanmax(cg[4], axis=1) - np.nanmax(cg[16], axis=1)
    fin = np.nanmax(cg[5], axis=1) - np.nanmax(cg[4], axis=1)
    end_r = np.nanmax(bd + aoff, axis=1) + bar + fin
    end_s = np.nanmax(cs[5], axis=1)
    gain = float(np.nanmedian(end_s) - np.nanmedian(end_r))
    # fluid dynamic-B bound on the replayed TG stamps (info): every CTA busy until a common end
    bstart = cg[2] - dA + d
    bproc = np.maximum(bd - bstart, 1e-3)
    spd = nB / bproc
    T = []
    for r in range(bd.shape[0]):
        okr = np.isfinite(bstart[r]) & np.isfinite(spd[r])
        if not okr.any():
            continue
        s0, v0, tot = bstart[r][okr], spd[r][okr], nB[r][okr].sum()
        lo, hi = s0.min(), s0.max() + 2 * tot / v0.sum()
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (v0 * np.clip(mid - s0, 0, None)).sum() < tot:
                lo = mid
            else:
                hi = mid
        T.append(hi + 0.5 * float(np.nanmedian(1.0 / v0)) + float(np.nanmedian(aoff[r])) + bar[r] + fin[r])
    med = lambda v: None if not np.isfinite(v).any() else round(float(np.nanmedian(v)), 3)  # noqa: E731
    return {"gain_us": round(gain, 3), "end_V1s": round(float(np.nanmedian(end_s)), 3), "end_V1ts_replayed": round(float(np.nanmedian(end_r)), 3),
            "end_V1ts_measured": round(end_of(cg), 3), "sw_A": med(swA), "sw_B": med(swB), "entry": med(entry),
            "spin1": med(spin1), "spin2": med(spin2), "a0": round(a0, 3),
            "fluid_dynB_gain_us": round(float(np.nanmedian(end_s) - np.median(T)), 3) if T else None,
            "ctas_with_A_window": int(np.isfinite(swA).any(axis=0).sum()), "ctas_with_B_window": int(np.isfinite(swB).any(axis=0).sum())}


def clock_check(rs):
    """SM clock samples (jobs_r3.sh: OUT/clocks_arms.csv, every 200 ms) inside the timed windows of every process"""
    f = os.path.join(OUT, "clocks_arms.csv")
    if not os.path.exists(f):
        return False, "clock samples missing (clocks_arms.csv)"
    wins = [tuple(c["timed_window_epoch"]) for r in rs for c in r["cases"].values() if c.get("timed_window_epoch")]
    off = next((r["utc_offset_s"] for r in rs if r.get("utc_offset_s") is not None), None)
    vals, allv, thr = [], [], set()
    for line in open(f):
        p = [x.strip() for x in line.split(",")]
        try:
            dt = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f")
            # box-local time -> epoch with the run's own UTC offset (decide may run on another machine / time zone)
            ts = dt.timestamp() if off is None else dt.replace(tzinfo=datetime.timezone(datetime.timedelta(seconds=off))).timestamp()
            mhz = float(p[1].split()[0])
        except (ValueError, IndexError):
            continue
        allv.append(mhz)
        if any(w0 - 0.25 <= ts <= w1 + 0.25 for w0, w1 in wins):
            vals.append(mhz)
            if len(p) > 4:
                thr.add(p[4])
    src = "timed windows"
    if len(vals) < 3:
        return False, f"only {len(vals)} clock samples inside the timed windows ({len(allv)} in the job)"
    med = statistics.median(vals)
    ok = med >= CLK_MIN_MED and min(vals) >= med - CLK_SPREAD
    return ok, (f"SM MHz in the {src}: n={len(vals)} min={min(vals)} median={med} max={max(vals)} "
                f"(steady: median >= {CLK_MIN_MED}, min >= median - {CLK_SPREAD}); throttle reasons seen {sorted(thr)}")


def _verdict(go, stop, invalid, missing, stop_label="STOP"):
    """round 3b fix (Kimi review, before data): INVALID > missing data (INCONCLUSIVE) > GO > STOP / FAIL > INCONCLUSIVE"""
    if invalid:
        return "INVALID"
    if missing:
        return "INCONCLUSIVE"
    if go:
        return "GO"
    if stop:
        return stop_label
    return "INCONCLUSIVE"


def decide():
    import numpy as np
    fs = sorted(glob.glob(os.path.join(OUT, "r3_h200_p[0-9].json")))
    if C.LOCAL or os.environ.get("R3_DECIDE_LOCAL"):
        fs = sorted(glob.glob(os.path.join(OUT, "r3_*.json")))
    rs = [json.load(open(f)) for f in fs]
    npz = [np.load(f.replace("/r3_", "/r3_cta_").replace(".json", ".npz")) for f in fs]
    lines = []
    clk_ok, clk_msg = clock_check(rs) if rs else (False, "no runs")
    lines.append(f"CLOCK {'STEADY' if clk_ok else 'NOT_STEADY_OR_MISSING'}: {clk_msg}")
    n_ok = len(rs) >= 2
    pdv = lambda r, bs, k: r["cases"].get(f"bs{bs}", {}).get("paired_diff_us", {}).get(k, [None])[0]  # noqa: E731
    arm_of = lambda x: x.split(":")[0].split()[-1]  # noqa: E731  ("bs16 V1w: msg" -> "V1w")
    ref_arms = {arm_of(x) for r in rs for x in r.get("ref_fail", [])}
    st_arms = {arm_of(x) for r in rs for x in r.get("stamp_missing", [])}
    proc_missing = [] if n_ok else [f"processes {len(rs)} < 2"]

    def invalid(arms, timing=True):
        """data-validity failures of the arms a section uses (V1n, the timing baseline, is in every section)"""
        out = [f"{a} reference check failed" for a in sorted(ref_arms & set(arms) | ref_arms & {"V1n"})]
        out += [f"{a} stamps missing" for a in sorted(st_arms & set(arms))]
        if timing and not clk_ok:
            out.append("clock not steady / missing")
        return out
    # ---------------- IDEA 1
    d = {bs: [pdv(r, bs, "V1w-V1n") for r in rs] for bs in (1, 8, 16)}
    miss1 = proc_missing + [f"bs{b}" for b in d if any(v is None for v in d[b])]
    inv1 = invalid(("V1n", "V1w", "V1ws", "V1s"))
    for r in rs:
        ru = r.get("res_usage") or {}
        for bs in (1, 8, 16):
            b0, b1 = ru.get(f"bs{bs}_V1n"), ru.get(f"bs{bs}_V1w")
            if not b0 or not b1:
                inv1.append(f"bs{bs} res_usage missing (spill check impossible)")
            elif b1.get("LOCAL", 0) > b0.get("LOCAL", 0) or b1.get("STACK", 0) > b0.get("STACK", 0):
                inv1.append(f"bs{bs} V1w spills ({b0} -> {b1})")
    inv1 = sorted(set(inv1))
    ok1 = not miss1
    go1 = ok1 and all(v <= I1_GO16 for v in d[16]) and all(v <= I1_MAX18 for v in d[1] + d[8])
    stop1 = ok1 and any(v > I1_STOP16 for v in d[16])
    v1 = _verdict(go1, stop1, inv1, miss1)
    cad = {}
    for i, z in enumerate(npz):
        for bs in (1, 8, 16):
            if f"V1s_bs{bs}" in z.files and f"V1ws_bs{bs}" in z.files:
                cs, cw = _cols(z[f"V1s_bs{bs}"]), _cols(z[f"V1ws_bs{bs}"])
                cad.setdefault(bs, []).append({ph: [round(float(np.nanmedian(cadence(cs, ph))), 4),
                                                    round(float(np.nanmedian(cadence(cw, ph))), 4)] for ph in ("A", "B")})
    trig = (v1 not in ("GO", "INVALID") and bool(cad.get(16)) and len(cad[16]) >= 2
            and all(c["A"][1] <= c["A"][0] - I3_CAD for c in cad[16]))
    info1 = {f"bs{bs}": {k: [pdv(r, bs, k) for r in rs] for k in ("V1w-V1n", "V1z-V1n", "V1w-V1z", "V1ws-V1w", "V1s-V1n")}
             for bs in (1, 8, 16)}
    lines.append(f"IDEA1 {v1} (rule: V1w-V1n bs16 <= {I1_GO16} and bs1/bs8 <= +{I1_MAX18} in every process = GO; "
                 f"bs16 > {I1_STOP16} in any = STOP; INVALID first) values {json.dumps({f'bs{b}': d[b] for b in d})}"
                 + (f"; INVALID: {inv1}" if inv1 else "") + (f"; missing: {miss1}" if miss1 else ""))
    lines.append("IDEA1_INFO " + json.dumps(info1))
    lines.append("IDEA1_CADENCE us/unit [V1s, V1ws] " + json.dumps({f"bs{b}": v for b, v in cad.items()}))
    lines.append(f"IDEA3_TRIGGER {'yes' if trig else 'no'} (V1ws A cadence <= V1s - {I3_CAD} us/unit at bs16 in every process, IDEA1 neither GO nor INVALID)")
    # ---------------- IDEA 2
    per, miss2, inv2 = {}, list(proc_missing), invalid(("V1n", "V1s", "V1t", "V1ts"))
    for i, (r, z) in enumerate(zip(rs, npz)):
        G = r.get("grid", 132)
        if "V1s_bs1" not in z.files:
            miss2.append(f"p{i + 1}: V1s bs1 stamps (a0)")
            continue
        c1 = _cols(z["V1s_bs1"])
        a0 = float(np.nanmedian(np.nanmedian(c1[11] - c1[10], axis=1)))
        if not np.isfinite(a0):
            inv2.append(f"p{i + 1}: a0 (bs1 V1s first-entry spin) not finite")
            continue
        for bs in (8, 16):
            if f"V1ts_bs{bs}" not in z.files or f"V1s_bs{bs}" not in z.files:
                miss2.append(f"p{i + 1}: bs{bs} stamps")
                continue
            p = tg_replay(_cols(z[f"V1s_bs{bs}"]), _cols(z[f"V1ts_bs{bs}"]), a0)
            if p["ctas_with_A_window"] < 0.5 * G or p["ctas_with_B_window"] < 0.5 * G:   # unit validation of the TG windows
                inv2.append(f"p{i + 1} bs{bs}: TG segment windows in {p['ctas_with_A_window']} / {p['ctas_with_B_window']} of {G} CTAs")
            if not np.isfinite(p["gain_us"]):
                inv2.append(f"p{i + 1} bs{bs}: replay gain not finite")
            per.setdefault(bs, []).append(p)
    inv2 = sorted(set(inv2))
    ok2 = not miss2 and all(len(per.get(bs, [])) == len(rs) for bs in (8, 16))
    if not ok2 and not miss2:
        miss2.append("replay rows missing")
    spin_ok = lambda p: p["spin1"] is not None and p["spin1"] <= max(I2_SPIN_GO, p["a0"] + I2_SPIN_A0)  # noqa: E731
    go2 = ok2 and all(p["gain_us"] >= I2_GO and spin_ok(p) for bs in (8, 16) for p in per[bs])
    stop2 = ok2 and any(p["gain_us"] < I2_STOP or (p["spin1"] is not None and p["spin1"] > I2_SPIN_STOP) for bs in (8, 16) for p in per[bs])
    v2 = _verdict(go2, stop2, inv2, miss2)
    lines.append(f"IDEA2 {v2} (rule: replay gain at d={I2_D} >= {I2_GO} us at bs8 and bs16 AND V1ts first-entry spin <= "
                 f"max({I2_SPIN_GO}, a0 + {I2_SPIN_A0}) in every process = GO; gain < {I2_STOP} or spin > {I2_SPIN_STOP} "
                 f"in any = STOP; INVALID first) " + json.dumps({f"bs{b}": [{k: p[k] for k in ('gain_us', 'spin1', 'a0')} for p in per.get(b, [])] for b in (8, 16)})
                 + (f"; INVALID: {inv2}" if inv2 else "") + (f"; missing: {miss2}" if miss2 else ""))
    lines.append("IDEA2_INFO " + json.dumps({f"bs{b}": per.get(b, []) for b in (8, 16)}))
    lines.append("IDEA2_TG_TODAY V1t-V1n " + json.dumps({f"bs{b}": [pdv(r, b, "V1t-V1n") for r in rs] for b in (8, 16)}))
    # ---------------- RELDIET (Sonnet idea 2)
    rd, invr, missr = {}, invalid(("V1n", "V1s", "V1r", "V1rs")), list(proc_missing)
    for i, (r, z) in enumerate(zip(rs, npz)):
        for bs in (1, 8, 16):
            if f"V1s_bs{bs}" in z.files and f"V1rs_bs{bs}" in z.files:
                cs, cr = _cols(z[f"V1s_bs{bs}"]), _cols(z[f"V1rs_bs{bs}"])
                cl = lambda c: float(np.nanmedian(np.nanmedian(c[17] - c[2], axis=1)))  # noqa: E731
                arr = lambda c: float(np.nanmedian(np.nanmedian(c[16] - c[3], axis=1)))  # noqa: E731
                bar = lambda c: float(np.nanmedian(np.nanmax(c[4], axis=1) - np.nanmax(c[16], axis=1)))  # noqa: E731
                sp1 = lambda c: float(np.nanmedian(np.nanmedian(c[11] - c[10], axis=1)))  # noqa: E731
                dv = pdv(r, bs, "V1r-V1n")
                e = {"dcl": round(cl(cs) - cl(cr), 3), "cl_V1s": round(cl(cs), 3), "cl_V1rs": round(cl(cr), 3),
                     "dV": None if dv is None else round(-dv, 3), "arrive_gap": [round(arr(cs), 3), round(arr(cr), 3)],
                     "barrier": [round(bar(cs), 3), round(bar(cr), 3)], "spin_first": [round(sp1(cs), 3), round(sp1(cr), 3)]}
                if bs in (8, 16) and not (np.isfinite(e["cl_V1s"]) and np.isfinite(e["cl_V1rs"])):   # unit validation: credit stamps
                    invr.append(f"p{i + 1} bs{bs}: credit stamps missing (credit_lag not finite)")
                if bs in (8, 16) and e["dV"] is None:
                    missr.append(f"p{i + 1} bs{bs}: V1r-V1n")
                rd.setdefault(bs, []).append(e)
    invr = sorted(set(invr))
    okr = not missr and all(len(rd.get(bs, [])) == len(rs) for bs in (8, 16))
    if not okr and not missr:
        missr.append("V1s / V1rs stamps missing in the npz")
    go_r = okr and all(e["dcl"] >= RD_CL_GO and e["dV"] >= RD_DV_GO for bs in (8, 16) for e in rd[bs])
    fail_r = okr and all(e["dcl"] < RD_CL_FAIL for bs in (8, 16) for e in rd[bs])
    vr = _verdict(go_r, fail_r, invr, missr, "FAIL")
    lines.append(f"RELDIET {vr} (rule: dcl >= {RD_CL_GO} and dV >= {RD_DV_GO} us at bs8 and bs16 in every process = GO; "
                 f"dcl < {RD_CL_FAIL} at both in every process = FAIL; INVALID first) " + json.dumps({f"bs{b}": rd.get(b, []) for b in (1, 8, 16)})
                 + (f"; INVALID: {invr}" if invr else "") + (f"; missing: {missr}" if missr else ""))
    # ---------------- ABLATION ladder (Sonnet idea 3, timing only; the ablation arms are never output-checked by design)
    ab = {bs: [{"cut_E123": None if pdv(r, bs, "V1a3-V1n") is None else round(-pdv(r, bs, "V1a3-V1n"), 3),
                "E1": pdv(r, bs, "V1a1-V1n"), "E2": pdv(r, bs, "V1a2-V1a1"), "E3": pdv(r, bs, "V1a3-V1a2")} for r in rs] for bs in (8, 16)}
    inva = invalid(("V1n",))
    missa = list(proc_missing) + [f"bs{bs}: V1a3-V1n" for bs in (8, 16) if any(e["cut_E123"] is None for e in ab[bs])]
    oka = not missa
    go_a = oka and all(e["cut_E123"] >= AB_GO16 for e in ab[16]) and all(e["cut_E123"] >= AB_GO8 for e in ab[8])
    fail_a = oka and any(e["cut_E123"] < AB_FAIL16 for e in ab[16])
    va = _verdict(go_a, fail_a, inva, missa, "FAIL")
    lines.append(f"ABLATION {va} (TIMING ONLY, never shippable; rule: V1n - V1a3 >= {AB_GO16} us at bs16 and >= {AB_GO8} at bs8 in every "
                 f"process = GO; < {AB_FAIL16} at bs16 in any = FAIL; INVALID first) " + json.dumps({f"bs{b}": ab[b] for b in (8, 16)})
                 + (f"; INVALID: {inva}" if inva else "") + (f"; missing: {missa}" if missa else ""))
    # ---------------- D3 rider (info only; same validity precedence)
    d3 = {f"bs{bs}": [r["cases"].get(f"bs{bs}", {}).get("d3") for r in rs] for bs in (1, 8, 16)}
    invd = invalid(("V1n", "V1d"))
    for i, r in enumerate(rs):
        need = 0.9 * r.get("rounds", ROUNDS)
        for bs in (1, 8, 16):
            s3 = r["cases"].get(f"bs{bs}", {}).get("d3")
            if s3 is None:
                invd.append(f"p{i + 1} bs{bs}: no D3 summary")
            elif s3.get("replays_ok", 0) < need:   # unit validation: per-B-unit stamps / job table decoded
                invd.append(f"p{i + 1} bs{bs}: D3 decoded {s3.get('replays_ok', 0)} replays < 90 %")
    invd = sorted(set(invd))
    vd = "INVALID" if invd else ("INCONCLUSIVE" if proc_missing else "VALID")
    lines.append(f"D3 {vd} (info only; INVALID first) " + json.dumps(d3) + (f"; INVALID: {invd}" if invd else "")
                 + (f"; missing: {proc_missing}" if proc_missing else ""))
    ncu_f = os.path.join(OUT, "ncu3_summary.json")
    lines.append("NCU " + (open(ncu_f).read().replace("\n", " ") if os.path.exists(ncu_f) else "missing (jobs_r3.sh ncu not run yet)"))
    for l in lines:
        print(l, flush=True)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "decide.txt"), "w").write("\n".join(lines) + "\n")
    return 0


def build_only():
    """compile every arm module for SHAPES (PRMT suffix as prepare picks it for the reference weights) without weights or
    kernel launches: the local sm_120 compile step before the timed run (keeps each gpurun job under its cap)"""
    import concurrent.futures
    mod = C.load(PROBE, "r3p")
    sfx = ("-DOKC_PRMTSC=1",)
    builds = all_builds(mod, sfx, SHAPES)
    log(f"R3_BUILD_ONLY {len(builds)} modules shapes={SHAPES}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 if C.LOCAL else 4) as ex:
        list(ex.map(mod._ext, builds))
    log("R3_BUILD_ONLY_DONE")
    return 0


if __name__ == "__main__":
    if "--build-only" in sys.argv:
        sys.exit(build_only())
    if "--decide" in sys.argv:
        sys.exit(decide())
    if len(sys.argv) > 1 and sys.argv[1] == "arms":
        sys.exit(run_arms())
    print(__doc__)
    sys.exit(2)
