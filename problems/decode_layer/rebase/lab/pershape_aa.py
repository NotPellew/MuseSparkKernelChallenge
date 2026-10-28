"""Per-shape B/A vs the per-shape A/A: per block the median of the 40 paired B/A ratios, log; difference of means
between the arm and the A/A over 6 + 6 blocks, Welch-style SE, t(0.975, df 10) = 2.228.
usage (lab/results/): python3 ../pershape_aa.py out_<arm> out_<aa>"""
import json, math, statistics, sys


def load(d):
    out = {}
    for b in range(1, 7):
        j = json.load(open(f"{d}/block_{b}.json"))
        for k, v in j.items():
            if k.startswith("_"): continue
            out.setdefault(k, []).append(math.log(statistics.median(y / x for x, y in zip(v["A"], v["B"]))))
    return out
X, A = load(sys.argv[1]), load(sys.argv[2])
def name(k):
    b = k.split("batch ")[1].split(",")[0]; l = "sliding" if "sliding" in k else "full"
    return f"{'verify' if 'q_len 8' in k else 'decode'} {b} {l}"
print(f"{'shape':20s} {'A/A':>7s} {'B/A':>7s}  diff [95% CI]")
for k in sorted(X, key=lambda k: ("q_len 8" in k, int(k.split('batch ')[1].split(',')[0]), "full" in k)):
    x, a = X[k], A[k]
    d = statistics.mean(x) - statistics.mean(a)
    se = math.sqrt(statistics.variance(x) / len(x) + statistics.variance(a) / len(a))
    t = 2.228
    lo, hi = d - t * se, d + t * se
    tag = "WIN" if hi < 0 else ("LOSS" if lo > 0 else "noise")
    print(f"{name(k):20s} {math.exp(statistics.mean(a)):.4f} {math.exp(statistics.mean(x)):.4f}  {100*d:+.2f}% [{100*lo:+.2f}, {100*hi:+.2f}] {tag}")
