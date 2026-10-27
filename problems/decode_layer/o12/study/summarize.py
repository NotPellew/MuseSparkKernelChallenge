"""Summarize the o12 routing study (route_num.py npz files): per shape, the same fresh seeds through o10f (f_*, old C1)
and o10g (g_*, fixed C1). Columns per variant: tokens, D_t p99 / p99.9 / max, tokens with D_t > 0.03, KEEP stat
counts (> 0.015 / 0.02 / 0.025 / 0.03 = check failure), and the judge's check_routing failures on the layer's own ids.
usage: python summarize.py <study dir>"""
import glob
import os
import sys

import numpy as np

d = sys.argv[1]
shapes = sorted({os.path.basename(p)[2:-4] for p in glob.glob(os.path.join(d, "[fg]_*.npz"))})
rows = []
tot = {}
for sh in shapes:
    for run, label in (("f", "o10f (old C1)"), ("g", "o10g (fixed C1)")):
        p = os.path.join(d, f"{run}_{sh}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        vs = [("lay", label)] + ([("bq_e4", "emu C1 q (exact)"), ("bq_sg", "emu SGLang q"), ("fa3emu", "emu FA3 (q8, P8)"),
                                   ("e4", "E4M3 reference")] if run == "g" else [])
        nseeds = len(z["lay_keep"])
        fails = int(sum(1 for m in z["route_msg"] if m)) if "route_msg" in z else -1
        for v, name in vs:
            D = z[f"{v}_D"]
            D = D[D > -1]
            k = z[f"{v}_keep"]
            key = (run, v)
            t = tot.setdefault(key, [0, 0, 0, 0, 0, 0, 0, name])
            t[0] += nseeds
            t[1] += D.size
            t[2] += int((D > 0.03).sum())
            t[3] += int((k > 0.015).sum())
            t[4] += int((k > 0.02).sum())
            t[5] += int((k > 0.03).sum())
            t[6] += fails if v == "lay" else 0
            rows.append(f"| {sh} | {name} | {nseeds} | {np.percentile(D, 99):.4f} | {np.percentile(D, 99.9):.4f} | "
                        f"{D.max():.4f} | {(D > 0.03).sum()} / {D.size} | {(k > 0.015).sum()} / {(k > 0.02).sum()} / "
                        f"{(k > 0.025).sum()} / {(k > 0.03).sum()} | {fails if v == 'lay' else ''} |")
print("| shape | variant | seeds | D_t p99 | p99.9 | max | tokens D_t>0.03 | KEEP >0.015/0.02/0.025/0.03 | layer check fails |")
print("|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
print("\nTOTAL")
for (run, v), t in tot.items():
    print(f"  {t[7]:20s} seeds {t[0]}, tokens {t[1]}, D_t>0.03 {t[2]} ({100 * t[2] / max(t[1], 1):.2f}%), KEEP>0.015 {t[3]}, "
          f">0.02 {t[4]}, >0.03 {t[5]}" + (f", layer check_routing failures {t[6]}" if v == "lay" else ""))
