"""M2a: dynamic B balancing alone (no TG, today's B start per CTA = its first B landed), fluid, + half a unit;
B processing per CTA as measured minus later-entry spins. Also M2a with a per-claimed-unit overhead."""
import numpy as np
from tl import load, col, ranges, JOBS, RBB, G
def nj(units, rb): return len(set(u // rb for u in units))
for ov in (0.0, 0.05):
    print(f'--- per-unit claim/switch overhead in the dynamic part: {ov} us')
    for bs in ('bs1', 'bs8', 'bs16'):
        res = []
        for p in ('p1', 'p2'):
            a = load(p, 'V1s', bs); rg = ranges(JOBS[bs], bs)
            nB = np.array([len(x[1]) for x in rg], float)
            fB, Bd, arr, pas, ex, s10, s11, ssum = (col(a, s) for s in (12, 3, 16, 4, 5, 10, 11, 14))
            ok = np.all(np.isfinite(np.stack([fB, Bd, arr, ex, s10, s11, ssum], 0)), axis=(0, 2))
            fB, Bd, arr, pas, ex, s10, s11, ssum = (x[ok] for x in (fB, Bd, arr, pas, ex, s10, s11, ssum))
            extra = np.clip(ssum - (s11 - s10), 0, None)
            bproc = Bd - fB - extra
            spd = nB / (bproc + ov * nB * 0.25)          # 25 % of B units claimed dynamically
            bar = np.nanmax(pas, 1) - np.nanmax(arr, 1); fin = np.nanmax(ex, 1) - np.nanmax(pas, 1)
            T = np.empty(len(fB))
            for r in range(len(fB)):
                lo, hi = fB[r].min(), fB[r].max() + 2 * nB.sum() / spd[r].sum()
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if (spd[r] * np.clip(mid - fB[r], 0, None)).sum() < nB.sum(): lo = mid
                    else: hi = mid
                T[r] = hi
            end = T + 0.5 * np.median(1 / spd) + np.nanmedian(arr - Bd) + bar + fin
            res.append(float(np.median(np.nanmax(ex, 1) - end)))
        print(f'  {bs}: dynamic B alone (today B start) gain {res[0]:.2f} / {res[1]:.2f} us')
