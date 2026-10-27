"""Project bf16_proj's geo-mean if the compressed kernel replaced the incumbent on the shapes where it measured faster.

  python dev/compress/project.py <check.log> [<check2.log> ...] [--router-us X]

Base per-shape times: dev/bottlenecks.csv `ours` (submitted run 4b1fbcd40e464cb7 / check 92531b5f681446e7 table) and
`sglang`. From each log's `LAB cz_main <layer> m<m> ... inc=<ev>/<span> ... best=<ev>/<span>` line the measured
saving d = inc_ev - best_ev (same run, same GPU, interleaved, cold L2) is subtracted from `ours` where d > 0 (the
compressed path would only be dispatched where it wins). With several logs, the per-shape median d is used.
Scores use the same load/weight model as dev/bottlenecks.py (geo-mean over loads of sum(sglang)/sum(ours)).
"""
import csv
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "bottlenecks.csv")
LINE = re.compile(r"LAB cz_main (\w+) m(\d+) n\d+ inc=([\d.]+)/(\S+) .*?best=([\d.]+)/(\S+) d=")
LOAD_M = {"decode 1": 1, "decode 16": 16, "decode 32": 32, "verify 1": 8, "verify 16": 128, "verify 32": 256}


def score(rows, times):
    loads = {}
    for r in rows:
        a = loads.setdefault(r["load"], [0.0, 0.0])
        a[0] += float(r["sglang"])
        a[1] += times[(r["load"], r["layer"])]
    sp = [s / y for s, y in loads.values()]
    return math.exp(sum(map(math.log, sp)) / len(sp)), {k: s / y for k, (s, y) in loads.items()}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    router_us = None
    if "--router-us" in sys.argv:
        router_us = float(sys.argv[sys.argv.index("--router-us") + 1])
    rows = list(csv.DictReader(open(CSV)))
    deltas, spans = {}, {}
    for p in args:
        for ln in open(p):
            mt = LINE.search(ln)
            if mt:
                layer, m, inc, inc_s, best, best_s = mt.groups()
                deltas.setdefault((layer, int(m)), []).append(float(inc) - float(best))
                try:
                    spans.setdefault((layer, int(m)), []).append(float(inc_s) - float(best_s))
                except ValueError:
                    pass
    cur = {(r["load"], r["layer"]): float(r["ours"]) for r in rows}
    base, base_l = score(rows, cur)
    new, new_s = dict(cur), dict(cur)
    print(f"{'load':<10}{'layer':<10}{'m':>4}{'ours':>8}{'d_ev':>7}{'d_span':>7}{'new':>8}")
    for r in rows:
        key = (r["layer"], int(r["m"]))
        if key in deltas:
            d = statistics.median(deltas[key])
            ds = statistics.median(spans[key]) if key in spans else float("nan")
            new[(r["load"], r["layer"])] = cur[(r["load"], r["layer"])] - max(0.0, d)
            if not math.isnan(ds):
                new_s[(r["load"], r["layer"])] = cur[(r["load"], r["layer"])] - max(0.0, ds)
            print(f"{r['load']:<10}{r['layer']:<10}{r['m']:>4}{cur[(r['load'], r['layer'])]:>8.2f}{d:>+7.2f}"
                  f"{ds:>+7.2f}{new[(r['load'], r['layer'])]:>8.2f}")
        if router_us is not None and r["layer"] == "router" and int(r["m"]) <= 32:
            new[(r["load"], r["layer"])] -= router_us
            new_s[(r["load"], r["layer"])] -= router_us
    s_ev, l_ev = score(rows, new)
    s_sp, _ = score(rows, new_s)
    print(f"\nbase geo-mean (bottlenecks.csv ours) {base:.4f}")
    print(f"projected (event-time deltas)        {s_ev:.4f}  ({100 * (s_ev / base - 1):+.1f}%)")
    print(f"projected (CUPTI-span deltas)        {s_sp:.4f}  ({100 * (s_sp / base - 1):+.1f}%)")
    print("per load: " + " ".join(f"{k}:{base_l[k]:.3f}->{l_ev[k]:.3f}" for k in base_l))
    if router_us is not None:
        print(f"(router m<=32 additionally -{router_us:.2f} us each)")


if __name__ == "__main__":
    main()
