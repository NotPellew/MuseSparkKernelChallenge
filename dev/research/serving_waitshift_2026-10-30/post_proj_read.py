#!/usr/bin/env python3
"""Wait-shift #2 trace read (zero cost; Yannic 2026-10-30 22:27 "ok keep me in the loop"). For every post_expert_proj
instance in the rehearsal traces: the kernel right before it on the same stream, gap = its start - that kernel's end
(negative = started before it ended), its duration, and overlap with other-stream kernels. Stock vs ours, c16 / c32."""
import gzip, json, statistics as st, collections, bisect, sys
POST = {16: "tst_128x64_64x8_1x2_h_bz_TNT", 32: "tst_128x128_64x6_2x1_v_bz_TNT"}
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]
for c in (16, 32):
    for arm in ("stock", "ourswgs"):
        p = f"h200/results/serving_rehearsal/shard62/{arm}/prof/{arm}_p0_c{c}-{arm}_p0_c{c}-TP-0.trace.json.gz"
        ev = [e for e in json.load(gzip.open(p))["traceEvents"] if e.get("cat") == "kernel" and e.get("ph") == "X"]
        by = collections.defaultdict(list)
        for e in ev: by[e["tid"]].append(e)
        for t in by: by[t].sort(key=lambda e: e["ts"])
        others_all = sorted((e["ts"], e["ts"] + e["dur"], e["tid"]) for e in ev)
        starts = [o[0] for o in others_all]
        groups = collections.defaultdict(lambda: {"gaps": [], "durs": [], "ovl": [], "prevdur": []})
        for t, ks in by.items():
            for i, e in enumerate(ks):
                if POST[c] not in e["name"] or i == 0: continue
                pv = ks[i - 1]
                key = "AFTER MoE (post_expert_proj)" if ("moe_fused" in pv["name"] or "post_expert_norm_weighted_sum" in pv["name"]) else "after " + pv["name"].split("(")[0].replace("void ", "")[:40]
                gr = groups[key]
                gr["gaps"].append(e["ts"] - (pv["ts"] + pv["dur"])); gr["durs"].append(e["dur"]); gr["prevdur"].append(pv["dur"])
                a, b = e["ts"], e["ts"] + e["dur"]; j = bisect.bisect_left(starts, a - 500); u = 0
                while j < len(others_all) and others_all[j][0] < b:
                    s0, s1, tid = others_all[j]
                    if tid != t: u += max(0, min(b, s1) - max(a, s0))
                    j += 1
                gr["ovl"].append(u)
        for key, gr in sorted(groups.items()):
            d, g, o, pd = gr["durs"], gr["gaps"], gr["ovl"], gr["prevdur"]
            print(f"c{c} {arm:8s} {key[:44]:44s} n={len(d)} dur med {st.median(d):6.2f} us (p10 {q(d,.1):6.2f} p90 {q(d,.9):6.2f}); "
                  f"gap {st.median(g):+.2f} us (p90 {q(g,.9):+.2f}); early-start {100*sum(x<0 for x in g)/len(g):.0f} %; other-stream ovl med {st.median(o):.2f}; prev dur med {st.median(pd):.2f}")
