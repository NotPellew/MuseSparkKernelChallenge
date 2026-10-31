#!/usr/bin/env python3
"""Prospective RTAB math only. Stdlib, CPU, no data inputs, no RNG, no GPU imports.

Run: python3 calculate.py
Writes deterministic CSV/JSON/Markdown beside this script. No empirical RTAB rates.
Exact probabilities mean finite binomial sums evaluated in double precision, with
explicit omitted probability mass; not interval-arithmetic certified arithmetic.
"""
from pathlib import Path
from functools import lru_cache
import bisect
import csv
import hashlib
import json
import math
import platform

ROOT = Path(__file__).resolve().parent
ALPHA = 0.05
GAMMA = ALPHA / 2  # M=1; multiplicity sensitivity separately below
DELTAS = (0.01, 0.001, 0.0001)  # ALL UNAPPROVED, absolute block probabilities
CAPS = (100, 1000, 10000, 100000)
EPS = 1e-12


def kl(x, p):
    if p == 0:
        return 0.0 if x == 0 else math.inf
    if p == 1:
        return 0.0 if x == 1 else math.inf
    return ((x * math.log(x / p)) if x else 0.0) + (
        ((1 - x) * math.log((1 - x) / (1 - p))) if x < 1 else 0.0)


def root_bisect(f, lo, hi, increasing, iterations=65):
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if (f(mid) < 0) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sampling_edge(p, v, upper):
    """Solve KL(x||p)=v for sampling concentration, x above/below p."""
    if p in (0, 1):
        return p
    endpoint = 1.0 if upper else 0.0
    if kl(endpoint, p) <= v:
        return endpoint
    return root_bisect(lambda x: kl(x, p) - v,
                       p if upper else 0, 1 if upper else p, upper)


def parameter_edge(x, v, upper):
    """Solve KL(x||p)=v for a conservative CP envelope in parameter p."""
    if upper and x == 1:
        return 1.0
    if not upper and x == 0:
        return 0.0
    return root_bisect(lambda p: kl(x, p) - v,
                       x if upper else 0, 1 if upper else x, upper)


def sufficient_power_n(delta, q, target=0.9, gamma=GAMMA):
    """Conservative >=target power for the CP gate under d=0, q discordance.

    Union-bound two sampling Chernoff tails, then enclose each CP bound by
    its Chernoff-inverted envelope. N is a sufficient budget, NOT minimal N90.
    """
    if q == 0:
        return zero_min(delta, gamma)
    p = q / 2
    def gap(n):
        bh = sampling_edge(p, math.log(2 / (1 - target)) / n, True)
        cl = sampling_edge(p, math.log(2 / (1 - target)) / n, False)
        return (parameter_edge(bh, math.log(1 / gamma) / n, True)
                - parameter_edge(cl, math.log(1 / gamma) / n, False))
    lo, hi = 1, 2
    while gap(hi) >= delta:
        hi *= 2
        if hi > 2**50:
            raise ArithmeticError('bounded search exceeded')
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if gap(mid) < delta:
            hi = mid
        else:
            lo = mid
    return hi


def zero_min(delta, gamma):
    n = math.floor(math.log(gamma) / math.log1p(-delta)) + 1
    assert -math.expm1(math.log(gamma) / n) < delta
    assert n == 1 or -math.expm1(math.log(gamma) / (n - 1)) >= delta
    return n


def beta_fraction(a, b, x):
    """Modified Lentz evaluation of DLMF 8.17.22 continued fraction."""
    tiny, tol = 1e-290, 3e-13
    qab, qap, qam = a + b, a + 1, a - 1
    c = 1.0
    d = 1 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1 / d
    h = d
    for m in range(1, 20001):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        c = 1 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        c = 1 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        change = d * c
        h *= change
        if abs(change - 1) < tol:
            return h
    raise ArithmeticError('continued fraction did not converge')


def ibeta(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        ans = bt * beta_fraction(a, b, x) / a
    else:
        ans = 1 - bt * beta_fraction(b, a, 1 - x) / b
    return min(1.0, max(0.0, ans))


def binom_sf(k, n, p):
    """P[Bin(n,p)>k], using DLMF 8.17.5."""
    if k < 0:
        return 1.0
    if k >= n:
        return 0.0
    return ibeta(k + 1, n - k, p)


@lru_cache(maxsize=250000)
def cp_upper(k, n, gamma=GAMMA):
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(gamma) / n)
    # F_p(k)=gamma, equivalently I_(1-p)(n-k,k+1)=gamma.
    return root_bisect(lambda p: ibeta(n-k, k+1, 1-p)-gamma,
                       k/n, 1.0, False, iterations=43)


@lru_cache(maxsize=250000)
def cp_lower(k, n, gamma=GAMMA):
    if k == 0:
        return 0.0
    if k == n:
        return math.exp(math.log(gamma) / n)
    return root_bisect(lambda p: binom_sf(k-1, n, p)-gamma,
                       0.0, k/n, True, iterations=43)


def support(n, p):
    """Chernoff-truncated binomial support with omitted mass <=2*EPS."""
    if p == 0:
        return 0, 0
    if p == 1:
        return n, n
    v = math.log(1/EPS) / n
    lo = max(0, math.floor(n * sampling_edge(p, v, False)))
    hi = min(n, math.ceil(n * sampling_edge(p, v, True)))
    assert hi - lo < 30000  # fixed CPU/memory bound
    return lo, hi


def exact_power(n, delta, p10, p01, gamma=GAMMA):
    """Finite trinomial sum, grouped as B then C|B. No simulation.

    P(C>=c|B=b) is binomial(n-b,p01/(1-p10)). c is found by monotone
    search over the CP lower bound. Both marginal supports are truncated;
    combined absolute omitted mass <=4*EPS (not floating point error).
    """
    if p10 == p01 == 0:
        return float(cp_upper(0,n,gamma) < delta), 0.0
    bl, bh = support(n, p10)
    cl, ch = support(n, p01)
    cs = list(range(cl, ch+1))
    lows = [cp_lower(c,n,gamma) for c in cs]
    probs = []
    for b in range(bl,bh+1):
        target = cp_upper(b,n,gamma) - delta
        cmin = cl + bisect.bisect_right(lows, target)  # strict U-L<delta
        if cmin > ch or cmin > n-b:
            continue
        if p10 == 0:
            pb = 1.0 if b == 0 else 0.0
        else:
            pb = math.exp(math.lgamma(n+1)-math.lgamma(b+1)-math.lgamma(n-b+1)
                          +b*math.log(p10)+(n-b)*math.log1p(-p10))
        pc = binom_sf(cmin-1,n-b,p01/(1-p10)) - binom_sf(ch,n-b,p01/(1-p10))
        probs.append(pb*max(0.0,pc))
    return min(1.0,max(0.0,math.fsum(probs))), 4*EPS


def write_csv(name, rows):
    with (ROOT/name).open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify():
    # Independent elementary binomial enumeration checks beta inversion.
    max_err = 0.0
    for n in (1,5,25,70):
        for p in (0.001,0.1,0.5,0.9):
            for k in range(n):
                direct = math.fsum(math.comb(n,j)*p**j*(1-p)**(n-j)
                                   for j in range(k+1,n+1))
                max_err = max(max_err,abs(binom_sf(k,n,p)-direct))
    assert max_err < 1e-11
    max_cp_err = 0.0
    for n in (10,100,10000,100000):
        for k in sorted(set((1,n//10,n//2,n-1))):
            u,l = cp_upper(k,n),cp_lower(k,n)
            max_cp_err = max(max_cp_err,
                abs(ibeta(n-k,k+1,1-u)-GAMMA),abs(binom_sf(k-1,n,l)-GAMMA))
    assert max_cp_err < 2e-8
    # Enumerate full trinomial law for small N against grouped-power routine.
    n,p10,p01,delta = 12,0.2,0.1,0.5
    brute = math.fsum(math.factorial(n)/(math.factorial(b)*math.factorial(c)*math.factorial(n-b-c))
        *p10**b*p01**c*(1-p10-p01)**(n-b-c)
        for b in range(n+1) for c in range(n-b+1)
        if cp_upper(b,n)-cp_lower(c,n)<delta)
    grouped, omitted = exact_power(n,delta,p10,p01)
    assert abs(brute-grouped) < omitted+1e-10
    return dict(max_small_binomial_error=max_err,max_CP_tail_residual=max_cp_err,
                brute_grouped_error=abs(brute-grouped),checks='PASS')


def main():
    checks = verify()
    resolution = []
    for m in (1,12,24,120):
        gamma = ALPHA/(2*m)
        for delta in DELTAS:
            n = zero_min(delta,gamma)
            resolution.append(dict(M=m,gamma=gamma,delta_UNAPPROVED=delta,
                minimum_N_zero_discordance=n,U_zero=-math.expm1(math.log(gamma)/n)))
    write_csv('zero_resolution.csv',resolution)

    # Baselines and discordances below are synthetic scenario parameters only.
    scenarios = [(0.0,0.0),(0.001,0.0002),(0.001,0.002),
                 (0.01,0.002),(0.01,0.02),(0.1,0.02),(0.1,0.2),(0.5,1.0)]
    power_rows, n_rows = [], []
    for p,q in scenarios:
        assert q <= 2*min(p,1-p)
        for delta in DELTAS:
            n90 = sufficient_power_n(delta,q)
            n_rows.append(dict(p_AA_SYNTHETIC=p,q_SYNTHETIC=q,d_true=0,
                delta_UNAPPROVED=delta,sufficient_N_power_at_least_90pct=n90,
                sufficient_N_global90_all12=sufficient_power_n(delta,q,1-0.1/12),
                sufficient_N_global90_all24=sufficient_power_n(delta,q,1-0.1/24)))
            for n in CAPS:
                power,omitted = exact_power(n,delta,q/2,q/2)
                power_rows.append(dict(p_AA_SYNTHETIC=p,q_SYNTHETIC=q,N=n,
                    delta_UNAPPROVED=delta,d_true=0,
                    P_NI_PASS_lower=power,P_NI_PASS_upper=min(1,power+omitted),
                    P_INCONCLUSIVE_lower=max(0,1-power-omitted),
                    P_INCONCLUSIVE_upper=1-power,omitted_mass_bound=omitted))
    write_csv('equal_risk_power.csv',power_rows)
    write_csv('sufficient_N90.csv',n_rows)

    # Bad-null boundary d=delta; construction has p_AA=.01, p10=(q+d)/2.
    null_rows=[]
    for delta in DELTAS:
        q=max(0.02,delta)
        for n in CAPS:
            power,err=exact_power(n,delta,(q+delta)/2,(q-delta)/2)
            null_rows.append(dict(N=n,delta_UNAPPROVED=delta,p_AA_SYNTHETIC=0.01,
                q_SYNTHETIC=q,d_true=delta,P_false_NI_lower=power,
                P_false_NI_upper=min(1,power+err),universal_typeI_bound=ALPHA))
    write_csv('bad_null_boundary.csv',null_rows)

    alternatives=[]
    for delta in DELTAS:
        for n in CAPS:
            d,q=delta/2,0.02
            power,err=exact_power(n,delta,(q+d)/2,(q-d)/2)
            alternatives.append(dict(N=n,delta_UNAPPROVED=delta,
                p_AA_SYNTHETIC=0.01,q_SYNTHETIC=q,d_true=d,
                P_NI_PASS_lower=power,P_NI_PASS_upper=min(1,power+err),
                P_INCONCLUSIVE_lower=max(0,1-power-err),P_INCONCLUSIVE_upper=1-power))
    write_csv('half_margin_power.csv',alternatives)

    fallback=[]
    for delta in DELTAS:
        fallback.append(dict(delta_UNAPPROVED=delta,
            minimum_N_zero_D=math.floor(2*math.log(1/ALPHA)/delta**2)+1,
            sufficient_N_global90_all12=math.floor(2*(math.sqrt(math.log(1/ALPHA))
                +math.sqrt(math.log(12/0.1)))**2/delta**2)+1))
    write_csv('heterogeneous_fallback.csv',fallback)

    budgets=[]
    for n in sorted(set([100,1000,10000,100000]+[zero_min(d,GAMMA) for d in DELTAS])):
        for sec in (1,10,60,900):
            budgets.append(dict(N=n,seconds_per_complete_block_CLAIMED=sec,
                hours=n*sec/3600,prepares_three_arms=3*n,
                launches_min_12cells_3arms_4000exposures=n*12*3*4000))
    write_csv('budget_sensitivity.csv',budgets)

    md=['# DERIVED-CPU summary; all scenario rates/margins UNAPPROVED','',
        '| delta | zero-discordance N, M=1 | M=12 | M=24 | M=120 |',
        '|---:|---:|---:|---:|---:|']
    for d in DELTAS:
        md.append('| '+str(d)+' | '+' | '.join(str(zero_min(d,ALPHA/(2*m)))
                                             for m in (1,12,24,120))+' |')
    md += ['', '| Synthetic q | sufficient N >=90% power, delta=.01 | .001 | .0001 |',
           '|---:|---:|---:|---:|']
    for q in sorted(set(q for _,q in scenarios)):
        md.append('| '+str(q)+' | '+' | '.join(str(sufficient_power_n(d,q)) for d in DELTAS)+' |')
    md += ['', '| N | q | delta | P(PASS), equal risk | P(INCONCLUSIVE) |',
           '|---:|---:|---:|---:|---:|']
    for row in power_rows:
        if row['p_AA_SYNTHETIC'] in (0,0.001,0.01,0.5) and row['N'] in (1000,10000,100000):
            md.append('| {N} | {q_SYNTHETIC} | {delta_UNAPPROVED} | {P_NI_PASS_lower:.6g} | {P_INCONCLUSIVE_upper:.6g} |'.format(**row))
    (ROOT/'calculation_summary.md').write_text('\n'.join(md)+'\n')
    receipt=dict(label='DERIVED-CPU: mathematical scenario calculations, NO RTAB observations',
        python=platform.python_version(),alpha=ALPHA,gamma=GAMMA,checks=checks,
        exact_power_absolute_truncation_bound=4*EPS,
        floating_point_caveat='double precision, tested residuals; no certified rounding enclosure',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        output_rows=dict(equal_risk=len(power_rows),sufficient_N90=len(n_rows),
                         bad_null=len(null_rows),half_margin=len(alternatives),
                         heterogeneous=len(fallback),zero_resolution=len(resolution),budgets=len(budgets)))
    (ROOT/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,sort_keys=True))


if __name__ == '__main__':
    main()
