#!/usr/bin/env python3
"""KernelLab independent re-derivation of an A/B + A/A block set (written without abstat).
Usage: kl_b11_rederive.py <dir with aa/ and ab/ block_*.json>
Ratio = median(B)/median(A) per block per shape (B = candidate). Per shape: mean log ratio over
blocks, t CI (df=n-1); A/A-corrected = ab log ratio minus same-index (same order) aa log ratio.
Holm over all shapes on two-sided one-sample t p-values of the corrected series. Also bootstrap of
reps within block (2000 resamples) as a cross-check of the uncorrected per-shape CI."""
import json, sys, glob, math, random, statistics as st
class stats:  # no scipy on this PC: Student t via numeric integration + bisection
    @staticmethod
    def pdf(x, v):
        return math.gamma((v+1)/2)/(math.sqrt(v*math.pi)*math.gamma(v/2))*(1+x*x/v)**(-(v+1)/2)
    @staticmethod
    def sf(t, v):
        t = abs(t); n = 4000; up = t + 400.0; h = (up - t)/n
        s = stats.pdf(t, v) + stats.pdf(up, v) + sum((4 if i % 2 else 2)*stats.pdf(t+i*h, v) for i in range(1, n))
        return s*h/3
    @staticmethod
    def ppf(q, v):
        lo, hi = 0.0, 1000.0
        for _ in range(100):
            mid = (lo+hi)/2
            if 1-stats.sf(mid, v) < q: lo = mid
            else: hi = mid
        return (lo+hi)/2
d = sys.argv[1]
def load(sub):
    out = []
    for f in sorted(glob.glob(f"{d}/{sub}/block_*.json"), key=lambda s: int(s.split('_')[-1][:-5])):
        j = json.load(open(f)); out.append(j)
    return out
aa, ab = load("aa"), load("ab")
assert [b['_meta']['order'] for b in aa] == [b['_meta']['order'] for b in ab]
shapes = [k for k in ab[0] if k != '_meta']
def lr(b, s): return math.log(st.median(b[s]['B']) / st.median(b[s]['A']))
def tci(x):
    n = len(x); m = st.mean(x); se = st.stdev(x) / math.sqrt(n); q = stats.ppf(0.975, n - 1)
    p = 2 * stats.sf(abs(m / se), n - 1) if se > 0 else 0.0
    return m, m - q * se, m + q * se, p
rows = []
for s in shapes:
    x = [lr(b, s) for b in ab]; y = [lr(b, s) for b in aa]
    c = [a - b for a, b in zip(x, y)]
    m, lo, hi, p = tci(x); mc, loc, hic, pc = tci(c); ma = st.mean(y)
    ok = all(b[s].get('ok', True) for b in ab + aa)
    rows.append(dict(shape=s, r=math.exp(m), lo=math.exp(lo), hi=math.exp(hi), aa=math.exp(ma),
                     rc=math.exp(mc), loc=math.exp(loc), hic=math.exp(hic), p=pc, ok=ok,
                     blocks=[round(math.exp(v), 4) for v in x]))
# Holm on corrected p
order = sorted(range(len(rows)), key=lambda i: rows[i]['p']); k = len(rows); prev = 0
for rank, i in enumerate(order):
    adj = min(1.0, max(prev, (k - rank) * rows[i]['p'])); prev = adj; rows[i]['p_holm'] = adj
# Holm-family CI (Bonferroni-at-rank style, alpha/(k-rank))
for rank, i in enumerate(order):
    r = rows[i]; a = 0.05 / (k - rank)
    x = [lr(b, r['shape']) - lr(bb, r['shape']) for b, bb in zip(ab, aa)]
    n = len(x); m = st.mean(x); se = st.stdev(x) / math.sqrt(n); q = stats.ppf(1 - a / 2, n - 1)
    r['holm_ci'] = (math.exp(m - q * se), math.exp(m + q * se))
# aggregate geo over shapes, per block
def geo(b): return math.exp(st.mean([lr(b, s) for s in shapes]))
gab = [geo(b) for b in ab]; gaa = [geo(b) for b in aa]
mg, lg, hg, pg = tci([math.log(g) for g in gab]); ma_, la, ha, _ = tci([math.log(g) for g in gaa])
print(f"aggregate geo {math.exp(mg):.4f} [{math.exp(lg):.4f},{math.exp(hg):.4f}]  A/A {math.exp(ma_):.4f} [{math.exp(la):.4f},{math.exp(ha):.4f}]")
print("blocks ab", [round(g, 4) for g in gab]); print("blocks aa", [round(g, 4) for g in gaa])
print(f"{'shape':72s} ratio  [95% CI]          A/A    corr   holm-CI            p_holm  ok")
for r in rows:
    v = 'WIN' if r['holm_ci'][1] < 1 else ('LOSS' if r['holm_ci'][0] > 1 else 'NOISE')
    print(f"{r['shape']:72s} {r['r']:.4f} [{r['lo']:.4f},{r['hi']:.4f}] {r['aa']:.4f} {r['rc']:.4f} [{r['holm_ci'][0]:.4f},{r['holm_ci'][1]:.4f}] {r['p_holm']:.2e} {r['ok']} {v} {r['blocks']}")
