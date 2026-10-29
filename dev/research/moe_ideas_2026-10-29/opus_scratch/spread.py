"""Systematic (per-CTA, stable across replays) vs random parts of the per-CTA phase times, round-2 c1b stamps (0640)."""
import numpy as np
from tl import load, col, ranges, JOBS, RBA, RBB, G
np.set_printoptions(precision=2, suppress=True, linewidth=160)
for bs in ('bs1', 'bs8', 'bs16'):
    rg = ranges(JOBS[bs], bs)
    nA = np.array([len(x[0]) for x in rg]); nB = np.array([len(x[1]) for x in rg])
    for p in ('p1', 'p2'):
        a = load(p, 'V1s', bs)
        fa, la, ad, fb, lb, bd, arr = (col(a, s) for s in (8, 9, 2, 12, 13, 3, 16))
        out = []
        for name, v in (('firstA', fa), ('Adone', ad), ('Aproc/unit', (ad - fa) / nA), ('Bproc/unit', (bd - fb) / nB), ('Bdone', bd)):
            m = np.nanmean(v, 0)                      # per-CTA mean over replays
            sys_sd = np.nanstd(m)                     # spread of CTA means
            rnd_sd = np.nanmean(np.nanstd(v, 0))      # mean within-CTA sd over replays
            out.append(f'{name} sys {sys_sd:.3f} rnd {rnd_sd:.3f}')
        # cross-process stability of the per-CTA B proc/unit and A proc/unit (same CTA index)
        print(f'{bs} {p}: ' + ' | '.join(out))
    # cross-process correlation of per-CTA means
    z1, z2 = load('p1', 'V1s', bs), load('p2', 'V1s', bs)
    for name, f in (('Aproc', lambda a: (col(a, 2) - col(a, 8)) / nA), ('Bproc', lambda a: (col(a, 3) - col(a, 12)) / nB),
                    ('Adone', lambda a: col(a, 2)), ('Bdone', lambda a: col(a, 3))):
        m1, m2 = np.nanmean(f(z1), 0), np.nanmean(f(z2), 0)
        print(f'   {name}: corr p1 vs p2 per-CTA means {np.corrcoef(m1, m2)[0,1]:.2f}; corr(Adone, Bproc) within p1 '
              f'{np.corrcoef(np.nanmean(col(z1,2),0), np.nanmean((col(z1,3)-col(z1,12))/nB,0))[0,1]:.2f}')
