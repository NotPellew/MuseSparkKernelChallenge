"""Measured inputs behind the puzzles, with the file or job each number comes from. Data only: no derived results."""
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

