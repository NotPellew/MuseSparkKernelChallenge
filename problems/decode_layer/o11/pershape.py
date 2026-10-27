"""Per-shape judge us (median_ns / 1e3) of okc status JSONs + paired ratios vs the first file (geo, weights as given).
usage: python3 o11/pershape.py <a.status.json> <b.status.json> ..."""
import json
import math
import sys


def shapes(p):
    d = json.load(open(p))
    r = d.get("result") or d
    out = {}
    for x in r["records"]:
        if x.get("event") != "benchmark":
            continue
        c = x["case"]
        tag = ("d" if c.get("q_len", 1) == 1 else "v") + str(c["batch"]) + c["layer"][0]
        out[tag] = (x["median_ns"] / 1e3, c.get("weight", 1), x["baseline_ns"] / 1e3)
    return out, r.get("speedup")


runs = [(p, *shapes(p)) for p in sys.argv[1:]]
tags = list(runs[0][1])
print("shape  w  " + "  ".join(f"{p.split('/')[-1][:14]:>14}" for p, _, _ in runs))
for t in tags:
    print(f"{t:5} {runs[0][1][t][1]:3} " + "  ".join(f"{r[t][0]:14.2f}" for _, r, _ in runs))
print("score     " + "  ".join(f"{s:14.4f}" for _, _, s in runs))
print("baseline-normalized speedup per shape (baseline_ns / median_ns of the same run):")
for t in tags:
    print(f"{t:5} {runs[0][1][t][1]:3} " + "  ".join(f"{r[t][2] / r[t][0]:14.4f}" for _, r, _ in runs))
p0, r0, _ = runs[0]
for p, r, s in runs[1:]:
    num = sum(r0[t][1] * math.log(r0[t][0] / r[t][0]) for t in tags)
    den = sum(r0[t][1] for t in tags)
    num2 = sum(r0[t][1] * math.log((r[t][2] / r[t][0]) / (r0[t][2] / r0[t][0])) for t in tags)
    print(f"{p.split('/')[-1]}: weighted geo of {p0.split('/')[-1]}/this = x{math.exp(num / den):.4f} (raw us); "
          f"speedup ratio this/{p0.split('/')[-1]} = x{math.exp(num2 / den):.4f}")
