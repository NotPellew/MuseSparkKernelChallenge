#!/usr/bin/env python3
"""Check every number in dev/research/yannic/SCHED_bandwidth_puzzles_2026-10-29.md (human set H1-H4) and produce the
ground truth of the swarm race pack (S1-S7, dev/research/yannic/model_race_2026-10-29b/verify/truth.json).
CPU only, stdlib only. All inputs are MEASURED values copied from the files named next to them.
  python3 dev/research/tools/sched_puzzles_check.py [--truth out.json]
"""
import json, math, sys

KB = 1024
# ---- MEASURED inputs -------------------------------------------------------------------------------------------
CURVE = [(4.0, 2.45), (12.6, 3.37), (28.5, 3.79), (61, 4.10), (87, 4.18), (128, 4.27)]  # MB, TB/s; ROOFLINE_np2b s1 (job 0245)
BW_ASYM = 4.45          # TB/s, one kernel >= 520 MB (0245)
BW_PEAK = 4.8           # TB/s nominal (kernel_map uses it for the 1.31 floor)
SM = 132
SPAN = {"d1s": 83.3, "d1f": 89.0, "v1s": 104.7, "v1f": 105.3, "v16s": 252.1, "v32s": 322.6,
        "d16s": 138.8, "d32s": 176.9}   # us, ROOFLINE_np2b per-shape headers (0235)
WEIGHT = {"d1s": 46, "d1f": 16, "v1s": 46, "v1f": 16, "v16s": 46, "v32s": 46, "d16s": 46, "d32s": 46}
UN = {  # K8 unpooler sk2 slice8_r192, np2b job 0235: MB, incr, dur
    "d1s": (6.33, 3.01, 5.62), "d1f": (6.33, 3.01, 5.62), "v1s": (6.39, 3.44, 4.66), "v1f": (6.39, 3.30, 4.64)}
U_BYTES = 1024 * 4096 * 3 // 2     # 12-bit U, 1024 rows x K 4096 = 6,291,456 B (cand_v2bw4 slice8_r192)
CTA_K8 = 128; ROWS_PER_CTA = 8
# o7splitk/COUNT.md (nsys v2bw4 / stack8b): K8 start before K7 end (overlap), K8 dur, K8 end after K7 end
HANDOFF = {"v2bw4 d1": (1.73, 4.53, 2.82), "v2bw4 d1 b": (1.73, 4.67, 2.93),
           "v2bw4 v1": (1.04, 4.74, 3.71), "v2bw4 v1 b": (1.22, 4.70, 3.52), "stack8b d1": (0.93, None, 3.82)}
LAB_16KB = (2.0, 2.8)   # TB/s with 132 CTAs x 16 KB in flight (dev/h200_lab/RESULTS.md l.18)
LAB_32KB = (4.2, 4.4)   # TB/s with >= 32 KB in flight per SM (same line)
SK2_PER_SM = 30e9       # B/s per SM, sk2 (ROOFLINE_np2b l.163)
# MoE phase A (ROOFLINE_np2b s4, job 0252): median CTA phase-A time, A spread (max - median), us
PHASE_A = {"v16s": (87.9, 11.3), "v32s": (114.7, 15.8), "d32s": (60.2, 4.4), "d16s": (40.2, 4.1)}
B_REP_SD = (0.3, 0.8)   # us, per-CTA rep-to-rep sd of B end (KB M-HOLES-BCUT, decode 0415)
RAND_SD = (0.4, 0.9)    # us, sd used for bound.py RANDOM_SPREAD (decode 0415 re-analysis)
CLAIM_RT = 0.39         # us per dependent __ldcg round trip (KB D-RF-GFF)
DYNTAIL = (104.1, 118.9)  # us T=32 static vs coarse dynamic ticket (KB D-DYNTAIL, 0471)
AA_DECODE = 0.26        # % shared A/A, 6 blocks (0375)
SUBMIT_BAR = 1.0        # % CI low end vs v2bw4 (GROKBOT 29zb)
QKV = dict(rows=2304, rpc=24, mb=28.49, incr96=10.21, incr132=10.03)   # 0235 / 0414 decode 1
O_L2 = (12.63, 3.87, 3.63)   # MB, us cold, us with whole stream in L2 (KB D-RF-PP, 0374)
PR_L2 = (16.0, 0.48)         # MB prefetched, us saved (same)

out = {}
def put(k, v, nd=4):
    out[k] = round(v, nd); print(f"{k:28s} {v:.{nd}f}")

def score(saved):   # percent, ROOFLINE_np2b definition
    return 100 * sum(WEIGHT[s] / 372 * math.log(SPAN[s] / (SPAN[s] - us)) for s, us in saved.items())

def curve_t(mb):    # lone-kernel time (us) by linear interpolation in time between measured sizes
    pts = [(m, m / bw) for m, bw in CURVE]
    for (m0, t0), (m1, t1) in zip(pts, pts[1:]):
        if m0 <= mb <= m1:
            return t0 + (mb - m0) / (m1 - m0) * (t1 - t0)
    raise ValueError(mb)

def emax_normal(n):  # E[max of n iid N(0,1)], numeric integration
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    h = 1e-3; return sum(x * n * Phi(x) ** (n - 1) * phi(x) * h for x in [i * h for i in range(-8000, 8000)])

print("== H1 / S2 / S3: which floor for K8")
L_lo = SM * 16 * KB / (LAB_16KB[1] * 1e12) * 1e6; L_hi = SM * 16 * KB / (LAB_16KB[0] * 1e12) * 1e6
L_32 = (SM * 32 * KB / (LAB_32KB[1] * 1e12) * 1e6, SM * 32 * KB / (LAB_32KB[0] * 1e12) * 1e6)
put("L_from16KB_lo_us", L_lo); put("L_from16KB_hi_us", L_hi)
put("L_from32KB_lo_us", L_32[0]); put("L_from32KB_hi_us", L_32[1])
L = 1.0
put("inflight_total_MB_L1", BW_ASYM * 1e12 * L * 1e-6 / 1e6)
put("inflight_per_SM_KB_L1", BW_ASYM * 1e12 * L * 1e-6 / SM / KB)
put("k8_cta_bytes_KB", U_BYTES / CTA_K8 / KB)
put("k8_cta_over_inflight", (U_BYTES / CTA_K8) / (BW_ASYM * 1e12 * L * 1e-6 / SM))
r_sm = BW_ASYM * 1e12 / SM
put("k8_cta_stream_us_asym", U_BYTES / CTA_K8 / r_sm * 1e6)
put("k8_cta_stream_us_sk2", U_BYTES / CTA_K8 / SK2_PER_SM * 1e6)
for s, (mb, incr, dur) in UN.items():
    fa = mb / BW_ASYM; fp = mb / BW_PEAK; fc = curve_t(mb); fl = L + mb / BW_ASYM
    put(f"{s}_floor_asym", fa); put(f"{s}_floor_peak", fp); put(f"{s}_floor_curve", fc); put(f"{s}_floor_little", fl)
    put(f"{s}_lost_asym", incr - fa); put(f"{s}_lost_curve", incr - fc); put(f"{s}_dur_minus_peakfloor", dur - fp)
put("score_K8_lost_curve_pct", score({s: UN[s][1] - curve_t(UN[s][0]) for s in UN}))
put("score_K8_lost_asym_pct", score({s: UN[s][1] - UN[s][0] / BW_ASYM for s in UN}))
put("score_K8_claim_4.6vs1.3_pct", score({s: 4.6 - 1.3 for s in UN}))

print("== H2 / S7: the K7 -> K8 handoff")
for k, (ov, dur, after) in HANDOFF.items():
    if dur: put(f"exposed_{k.replace(' ', '_')}", dur - ov)
# static model: the 128th K8 CTA lands at ~ K7 end, needs L + 48 KB / r, plus an epilogue we calibrate
work = L + U_BYTES / CTA_K8 / r_sm * 1e6
put("static_work_us", work)
epi = {"d1": (2.82 - work, 2.93 - work), "v1": (3.52 - work, 3.71 - work)}
for k, v in epi.items(): put(f"epi_{k}_lo", v[0]); put(f"epi_{k}_hi", v[1])
# dynamic row claiming over all 132 SMs, leads uniform on [0, overlap]: T* = L + bytes/(132 r) - mean lead
stream_all = U_BYTES / (SM * r_sm) * 1e6
put("stream_all_132_us", stream_all)
dyn = {}
for k, ov in (("d1", 1.73), ("v1", 1.04), ("v1b", 1.22)):
    T = L + stream_all - ov / 2
    assert T >= L, "a late lander would not get any work; model invalid"
    put(f"dyn_Tstar_{k}", T); dyn[k] = T
put("dyn_after_d1_lo", dyn["d1"] + epi["d1"][0]); put("dyn_after_d1_hi", dyn["d1"] + epi["d1"][1])
put("dyn_after_v1_lo", dyn["v1b"] + epi["v1"][0]); put("dyn_after_v1_hi", dyn["v1"] + epi["v1"][1])
sav_d1 = 2.82 - (dyn["d1"] + epi["d1"][0]); sav_v1_lo = 3.52 - (dyn["v1"] + epi["v1"][0]); sav_v1_hi = 3.71 - (dyn["v1b"] + epi["v1"][1])
put("dyn_save_d1", sav_d1); put("dyn_save_v1_a", sav_v1_lo); put("dyn_save_v1_b", sav_v1_hi)
put("score_dyn_pct", score({"d1s": sav_d1, "d1f": sav_d1, "v1s": min(sav_v1_lo, sav_v1_hi), "v1f": min(sav_v1_lo, sav_v1_hi)}))
# static C = 64: lands at the 64th exit (lead ~ overlap / 2 if uniform), work = L + 96 KB / r
w64 = L + 2 * U_BYTES / CTA_K8 / r_sm * 1e6
put("c64_work_us", w64)
put("c64_after_d1", w64 - 1.73 / 2 + epi["d1"][0]); put("c64_after_v1", w64 - 1.13 / 2 + epi["v1"][0])
put("row_unit_us", 4096 * 1.5 / r_sm * 1e6); put("unit8_us", 8 * 4096 * 1.5 / r_sm * 1e6)

print("== H3 / S6: phase-A spread, random or systematic")
e132 = emax_normal(132); put("Emax_132_std_normal", e132)
for sd in RAND_SD: put(f"rand_spread_sd{sd}", e132 * sd)
for s, (a, sp) in PHASE_A.items():
    put(f"{s}_spread_over_rand_hi", sp / (e132 * RAND_SD[1]))
for s in ("v16s", "v32s"):
    W = PHASE_A[s][0]; c = math.sqrt(W * CLAIM_RT)
    put(f"{s}_cstar_us", c); put(f"{s}_overhead_noahead", 2 * c); put(f"{s}_claims_at_cstar", W / c)
put("dyntail_loss_pct", 100 * (DYNTAIL[1] / DYNTAIL[0] - 1))
ub = {s: PHASE_A[s][1] - e132 * RAND_SD[0] for s in ("v16s", "v32s")}
put("ub_save_v16s", ub["v16s"]); put("ub_save_v32s", ub["v32s"]); put("score_ub_spread_pct", score(ub))

print("== H4 / S4: stop rule")
T8 = ["d1s", "d1f", "v1s", "v1f"]
put("score_0.5us_T8_pct", score({s: 0.5 for s in T8}))
put("score_1us_d1s_pct", score({"d1s": 1.0}))
def need(pct, shapes):
    lo, hi = 0.0, 50.0
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if score({s: m for s in shapes}) < pct else (lo, m)
    return lo
put("need_us_T8_for_AA", need(AA_DECODE, T8)); put("need_us_T8_for_submit", need(SUBMIT_BAR, T8))
put("need_us_T8_for_2xAA", need(2 * AA_DECODE, T8))
put("k8_incr_T8_mean", sum(UN[s][1] for s in T8) / 4)
put("weight_share_T8", sum(WEIGHT[s] for s in T8) / 372)

print("== S1: qkv waves (closed by 0395 / 0414)")
cta = QKV["rows"] / QKV["rpc"]; put("qkv_ctas", cta); put("qkv_waves", cta / SM)
put("qkv_rows_per_sm_ideal", QKV["rows"] / SM); put("qkv_busiest_over_ideal", QKV["rpc"] / (QKV["rows"] / SM))
t96 = QKV["mb"] * 1e6 / cta / SK2_PER_SM * 1e6; t132 = QKV["mb"] * 1e6 / SM / SK2_PER_SM * 1e6
put("qkv_t96_model", t96); put("qkv_t132_model", t132); put("qkv_pred_save", t96 - t132)
put("qkv_meas_save", QKV["incr96"] - QKV["incr132"]); put("qkv_meas_over_pred", (QKV["incr96"] - QKV["incr132"]) / (t96 - t132))

print("== S5: L2 reuse")
mb, tc, tl = O_L2
put("o_rate_cold", mb / tc); put("o_rate_l2", mb / tl); put("o_saved_pct", 100 * (tc - tl) / tc)
put("o_us_per_MB_saved", (tc - tl) / mb); put("pr_us_per_MB_saved", PR_L2[1] / PR_L2[0])
put("o_floor_asym", mb / BW_ASYM)

if "--truth" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--truth") + 1], "w"), indent=1)
