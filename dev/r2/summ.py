"""Summarise a check's per-shape table: loads, per-shape 'yours'. usage: python summ.py <profile.txt> [<other.txt> ...]"""
import math
import re
import sys

W = {}
for path in sys.argv[1:]:
    rows = {}
    for line in open(path):
        m = re.match(r"layer=(\S+) load=(\S+ \d+) m=(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x", line)
        if m:
            rows[(m[2], m[1], int(m[3]))] = (float(m[4]), float(m[5]))
    loads = {}
    for (ld, l, mm), (s, y) in rows.items():
        a = loads.setdefault(ld, [0.0, 0.0])
        a[0] += s
        a[1] += y
    sp = {ld: s / y for ld, (s, y) in loads.items()}
    g = math.exp(sum(math.log(v) for v in sp.values()) / len(sp))
    print(path.rsplit("/", 1)[-1], f"geo(own sums)={g:.4f}", " ".join(f"{k}:{v:.3f}" for k, v in sp.items()))
    W[path] = rows
if len(W) > 1:
    keys = sorted(next(iter(W.values())))
    print("shape".ljust(22) + "".join(p.rsplit("/", 1)[-1].split(".")[1][:6].rjust(8) for p in W))
    for k in keys:
        print(f"{k[1][:3]}{k[2]:<4}{k[0]:<14}" + "".join(f"{W[p][k][1]:8.2f}" for p in W))
