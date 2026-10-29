#!/usr/bin/env python3
"""Score race answers. Ground truth = dev/research/tools/sched_puzzles_check.py output (verify/check_out.json).
Per item: |rel err| <= 1 % -> 1 point, <= 5 % -> 0.5, else 0 (missing = 0). 36 items; S1a is not scored because the race prompt used "FINAL S1a = 96" as its format example.
  python3 verify/score.py [answer.md ...]   (default: every */answer.md and external/*)"""
import json, math, re, sys, glob, os
H = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(H, "check_out.json")))
sc = lambda d: 100 * 46 / 372 * math.log(83.3 / (83.3 - d))
MAP = {"S1b": C["qkv_waves"], "S1c": C["qkv_rows_per_sm_ideal"], "S1d": C["qkv_busiest_over_ideal"],
       "S1e": C["qkv_t96_model"], "S1f": C["qkv_t132_model"], "S1g": C["qkv_pred_save"], "S1h": C["qkv_meas_over_pred"],
       "S2a": C["d1s_floor_asym"], "S2b": C["d1s_floor_peak"], "S2c": C["d1s_floor_curve"], "S2d": C["v1s_floor_curve"],
       "S2e": C["d1s_lost_curve"], "S2f": C["v1s_lost_curve"],
       "S3a": C["L_from16KB_lo_us"], "S3b": C["L_from16KB_hi_us"], "S3c": C["inflight_per_SM_KB_L1"], "S3d": C["k8_cta_over_inflight"],
       "S4a": C["score_0.5us_T8_pct"], "S4b": C["score_1us_d1s_pct"], "S4c": C["need_us_T8_for_AA"], "S4d": C["need_us_T8_for_submit"],
       "S5a": C["o_rate_cold"], "S5b": C["o_rate_l2"], "S5c": C["o_saved_pct"], "S5d": C["o_us_per_MB_saved"], "S5e": C["pr_us_per_MB_saved"],
       "S6a": C["Emax_132_std_normal"], "S6b": C["rand_spread_sd0.9"], "S6c": C["v16s_spread_over_rand_hi"],
       "S6d": C["v16s_cstar_us"], "S6e": C["v16s_overhead_noahead"],
       "S7a": C["exposed_v2bw4_d1"], "S7b": C["exposed_v2bw4_v1"], "S7c": 30.2 + 4.53, "S7d": 4.53 - 2.80, "S7e": sc(4.53 - 2.80)}
if __name__ == "__main__":
    if "--truth" in sys.argv:
        json.dump({k: round(v, 5) for k, v in MAP.items()}, open(os.path.join(H, "truth.json"), "w"), indent=1); sys.exit()
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(H, "..", "*", "answer.md")) + glob.glob(os.path.join(H, "..", "external", "*")))
    for f in files:
        txt = open(f, errors="replace").read(); got = {}
        for k, v in re.findall(r"FINAL\s*\**\s*(S\d[a-h])\s*\**\s*[=:]\s*\**\s*([-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?)", txt):
            got.setdefault(k, float(v.replace(",", "")))
        pts, per, bad = 0.0, {}, []
        for k, t in MAP.items():
            p = 0.0
            if k in got:
                e = abs(got[k] - t) / abs(t); p = 1.0 if e <= 0.01 else 0.5 if e <= 0.05 else 0.0
            pts += p; per[k[:2]] = per.get(k[:2], 0) + p
            if p < 1: bad.append(f"{k}={got.get(k, 'missing')} (truth {t:.4g})")
        name = os.path.relpath(f, os.path.join(H, ".."))
        print(f"{name}: {pts:.1f}/{len(MAP)} found {len(got)} | " + " ".join(f"{s}:{v:g}" for s, v in per.items()))
        if bad: print("   misses: " + "; ".join(bad))
