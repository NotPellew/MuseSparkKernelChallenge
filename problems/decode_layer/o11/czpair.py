"""Twin-pair cz evidence: weighted geo of (cz speedup / plain speedup) over the 6 cz shapes vs the 6 unchanged shapes.
usage: python3 o11/czpair.py <plain.status.json> <cz.status.json> [...pairs]"""
import json
import math
import sys

CZ = {"d1s", "d1f", "v1s", "v1f", "d16s", "d16f"}


def sp(p):
    r = json.load(open(p))["result"]
    out = {}
    for x in r["records"]:
        if x.get("event") == "benchmark":
            c = x["case"]
            t = ("d" if c.get("q_len", 1) == 1 else "v") + str(c["batch"]) + c["layer"][0]
            out[t] = (x["baseline_ns"] / x["median_ns"], c.get("weight", 1))
    return out, r["speedup"]


a = sys.argv[1:]
tot = {"cz": [0.0, 0.0], "un": [0.0, 0.0]}
for i in range(0, len(a), 2):
    (P, sp_p), (C, sp_c) = sp(a[i]), sp(a[i + 1])
    g = {}
    for grp, keys in (("cz", CZ), ("un", set(P) - CZ)):
        num = sum(P[t][1] * math.log(C[t][0] / P[t][0]) for t in keys)
        den = sum(P[t][1] for t in keys)
        g[grp] = math.exp(num / den)
        tot[grp][0] += num
        tot[grp][1] += den
    print(f"{a[i].split('/')[-1]} -> {a[i + 1].split('/')[-1]}: score {sp_p:.4f} -> {sp_c:.4f}; cz shapes x{g['cz']:.4f}, "
          f"unchanged x{g['un']:.4f}, cz net of draw x{g['cz'] / g['un']:.4f}")
pc, pu = math.exp(tot["cz"][0] / tot["cz"][1]), math.exp(tot["un"][0] / tot["un"][1])
print(f"pooled: cz shapes x{pc:.4f}, unchanged x{pu:.4f}, net x{pc / pu:.4f} -> overall ~x{math.sqrt(pc / pu):.4f} "
      f"(cz shapes = half the weight) if the unchanged-shape ratio is pure draw")
