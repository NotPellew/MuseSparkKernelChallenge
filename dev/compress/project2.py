"""Project bf16_proj's geo-mean from lab_cz2 (CUDA czk) H200 logs. MEASUREMENT ONLY.

  python dev/compress/project2.py <check.log> [<check2.log> ...]

Base per-shape times: dev/bottlenecks.csv `ours` (submitted 4b1fbcd40e464cb7 table) and `sglang` (judge times, after
its ~4 us subtraction). From each `LAB c2_main <layer> m<m> ... | rerun inc=A comp=B triv=.. nopatch=.. plain@c=P
hint=H ...` line the paired saving d = A - B (same run, same GPU, interleaved, cold L2, the re-timed best config, so
no winner's-curse from the sweep) is subtracted from `ours` where d > 0 (the compressed path would only be
dispatched where it wins). Variants: 'comp' (MODE 1), 'best-of(comp, hint)', and 'compression only' = the plain
fragment-order kernel at the same config minus the compressed one (what the 12-bit format itself buys, on top of a
kernel-structure change). Several logs -> per-shape median. Same load/weight model as dev/bottlenecks.py.
"""
import csv
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "bottlenecks.csv")
LINE = re.compile(r"LAB c2_main (\w+) m(\d+) n\d+ inc=([\d.]+)/\S+ comp=([\d.]+)/\S+ \[(\S+)\].*?plain=([\d.]+)/\S+ "
                  r"\[(\S+)\] \| rerun inc=([\d.]+) comp=([\d.]+) triv=([\d.]+) nopatch=([\d.]+) plain@c=([\d.]+)"
                  r"(?: hint=([\d.]+) plainhint=([\d.]+))?(?: ca=([\d.]+) \[(\S+)\] caplain=([\d.]+) "
                  r"canop=([\d.]+))?")


def score(rows, times):
    loads = {}
    for r in rows:
        a = loads.setdefault(r["load"], [0.0, 0.0])
        a[0] += float(r["sglang"])
        a[1] += times[(r["load"], r["layer"])]
    sp = [s / y for s, y in loads.values()]
    return math.exp(sum(map(math.log, sp)) / len(sp)), {k: s / y for k, (s, y) in loads.items()}


def main():
    rows = list(csv.DictReader(open(CSV)))
    meas = {}
    for p in sys.argv[1:]:
        for ln in open(p):
            mt = LINE.search(ln)
            if not mt:
                continue
            g = mt.groups()
            layer, m = g[0], int(g[1])
            ri, rc, rt, rn, rp = (float(v) for v in g[7:12])
            rh = float(g[12]) if g[12] else rc
            ca = float(g[14]) if g[14] else rc
            meas.setdefault((layer, m), []).append(dict(inc=ri, comp=rc, triv=rt, nop=rn, plain=rp, hint=rh,
                                                        cfg=g[4], pcfg=g[6], plain_best=float(g[5]), ca=ca,
                                                        cacfg=g[15] or "-", caplain=float(g[16]) if g[16] else rp))
    cur = {(r["load"], r["layer"]): float(r["ours"]) for r in rows}
    base, base_l = score(rows, cur)
    variants = {"comp (reg-prefetch)": lambda d: d["inc"] - d["comp"],
                "comp (cp.async ring)": lambda d: d["inc"] - d["ca"],
                "best of comp/ca/hint": lambda d: d["inc"] - min(d["comp"], d["hint"], d["ca"]),
                "plain-kernel only": lambda d: d["inc"] - min(d["plain"], d["caplain"])}
    print(f"{'load':<10}{'layer':<10}{'m':>4}{'ours':>8}{'inc':>8}{'comp':>8}{'d':>7}{'plain@c':>8}{'triv':>7}"
          f"{'nopatch':>8}{'hint':>7}{'ca':>7}{'caplain':>8}  cfg / ca cfg")
    news = {}
    for vn, fn in variants.items():
        new = dict(cur)
        for r in rows:
            key = (r["layer"], int(r["m"]))
            if key in meas:
                d = statistics.median(fn(x) for x in meas[key])
                new[(r["load"], r["layer"])] = cur[(r["load"], r["layer"])] - max(0.0, d)
        news[vn] = new
    for r in rows:
        key = (r["layer"], int(r["m"]))
        if key in meas:
            x = meas[key][0]
            print(f"{r['load']:<10}{r['layer']:<10}{r['m']:>4}{cur[(r['load'], r['layer'])]:>8.2f}{x['inc']:>8.2f}"
                  f"{x['comp']:>8.2f}{x['inc'] - x['comp']:>+7.2f}{x['plain']:>8.2f}{x['triv']:>7.2f}{x['nop']:>8.2f}"
                  f"{x['hint']:>7.2f}{x['ca']:>7.2f}{x['caplain']:>8.2f}  {x['cfg']} / {x['cacfg']}")
    print(f"\nbase geo-mean (bottlenecks.csv ours) {base:.4f}")
    for vn, new in news.items():
        s, l = score(rows, new)
        print(f"projected [{vn:<20}] {s:.4f} ({100 * (s / base - 1):+.1f}%)  per load: " +
              " ".join(f"{k}:{base_l[k]:.3f}->{l[k]:.3f}" for k in base_l))


if __name__ == "__main__":
    main()
