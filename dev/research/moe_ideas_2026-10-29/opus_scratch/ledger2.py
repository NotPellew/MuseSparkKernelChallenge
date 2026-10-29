"""Time ledger at bs 1 / 8 / 16 from the round-2 stamp probe (box 0640, read-only flush, judge seeds J = 3 / 5 / 15,
1830 MHz, 2 processes x 150 replays). Event medians from stp_h200_p*.json; per-CTA pieces from stp_cta_h200_p*.npz
(median over CTAs of per-replay values, then median over replays; 'max' = max over CTAs per replay, median over
replays). Stamp cost is removed from the per-unit cadence with the measured V1s - V1n per unit."""
import json
import numpy as np
from tl import load, col, R

np.set_printoptions(precision=2, suppress=True)


def ev(p, bs):
    return json.load(open(R + f'stp_h200_{p}.json'))['cases'][bs]


rows = {}
for bs in ('bs1', 'bs8', 'bs16'):
    acc = []
    for p in ('p1', 'p2'):
        c = ev(p, bs)
        m = c['median_us']
        a = load(p, 'V1s', bs); v3 = load(p, 'V3s', bs)
        md = lambda arr, s: float(np.nanmedian(np.nanmedian(col(arr, s), 1)))
        mx = lambda arr, s: float(np.nanmedian(np.nanmax(col(arr, s), 1)))
        nA = c['stats']['A_units_per_cta_min_med_max'][1]; nU = c['stats']['units_per_cta_min_med_max'][1]; nB = nU - nA
        stamp_pu = (m['V1s'] - m['V1n']) / nU
        r = dict(
            V1n=m['V1n'], V2f=m['V2f'], V3=m['V3'],
            fixed_v1=m['V1s'] - mx(a, 5), fixed_v3=m['V3s'] - mx(v3, 5),
            pro_v1=md(a, 8), pro_v3=md(v3, 8),
            acad_v1=(md(a, 9) - md(a, 8)) / (nA - 1) - stamp_pu, acad_v3=(md(v3, 9) - md(v3, 8)) / (nA - 1),
            atail=md(a, 2) - md(a, 9), credit=md(a, 17) - md(a, 2),
            a2b=md(a, 12) - md(a, 2), spin=float(np.nanmedian(np.nanmedian(col(a, 14), 1))),
            bcad_v1=(md(a, 13) - md(a, 12)) / (nB - 1) - stamp_pu, bcad_v3=(md(v3, 13) - md(v3, 9)) / nB,
            btail=md(a, 3) - md(a, 13), bspread=mx(a, 3) - md(a, 3), arrive=mx(a, 16) - mx(a, 3),
            barrier=mx(a, 4) - mx(a, 16), final=mx(a, 5) - mx(a, 4),
            v3_tail=mx(v3, 5) - md(v3, 13), nA=nA, nB=nB, stamp_pu=stamp_pu)
        acc.append(r)
    rows[bs] = {k: (acc[0][k] + acc[1][k]) / 2 for k in acc[0]}

keys = [('V1n', 'event V1n (c1b)'), ('V2f', 'event V2f (no math, no final)'), ('V3', 'event V3 (pure stream)'),
        ('fixed_v1', 'fixed: event - in-kernel end, c1b'), ('fixed_v3', 'fixed, V3'),
        ('pro_v1', 'start -> first A landed, c1b'), ('pro_v3', 'same, V3'),
        ('acad_v1', 'A cadence us/unit, c1b (stamps removed)'), ('acad_v3', 'A cadence, V3'),
        ('atail', 'A tail: last A landed -> A done'), ('credit', 'helper credit lag after A done'),
        ('a2b', 'own A done -> first B landed (median CTA)'), ('spin', 'readiness spin sum (median CTA)'),
        ('bcad_v1', 'B cadence us/unit, c1b (stamps removed)'), ('bcad_v3', 'B cadence, V3'),
        ('btail', 'B tail: last B landed -> B done'), ('bspread', 'B-end spread: max - median B done'),
        ('arrive', 'max B done -> max barrier arrive'), ('barrier', 'barrier: max arrive -> pass'),
        ('final', 'final: pass -> last exit'), ('v3_tail', 'V3: median last landed -> last exit'),
        ('nA', 'A units / CTA (median)'), ('nB', 'B units / CTA (median)'), ('stamp_pu', 'stamp cost us / unit')]
print('| piece | bs1 | bs8 | bs16 |')
print('|---|---|---|---|')
for k, name in keys:
    print(f'| {name} | ' + ' | '.join(f'{rows[b][k]:.3f}' if isinstance(rows[b][k], float) else str(rows[b][k]) for b in rows) + ' |')

# decomposition of V1n - V3 (event) into ledger groups
print()
print('| group (c1b - V3, us) | bs1 | bs8 | bs16 |')
print('|---|---|---|---|')
for b in rows:
    r = rows[b]
    r['g_total'] = r['V1n'] - r['V3']
    r['g_pro'] = r['pro_v1'] - r['pro_v3'] + (r['fixed_v1'] - r['fixed_v3'])
    r['g_cad'] = (r['acad_v1'] - r['acad_v3']) * (r['nA'] - 1) + (r['bcad_v1'] - r['bcad_v3']) * (r['nB'] - 1)
    r['g_bnd'] = r['atail'] + r['a2b'] - r['acad_v3'] - r['bcad_v3']   # vs the stream's own one-unit step at the boundary
    r['g_end'] = r['g_total'] - r['g_pro'] - r['g_cad'] - r['g_bnd']
for k, name in (('g_total', 'total V1n - V3'), ('g_cad', 'consumer cadence (A + B units)'), ('g_bnd', 'A->B boundary'),
                ('g_pro', 'prologue (+ fixed difference)'), ('g_end', 'end: B tail + spread + barrier + final - stream tail')):
    print(f'| {name} | ' + ' | '.join(f'{rows[b][k]:.2f}' for b in rows) + ' |')
