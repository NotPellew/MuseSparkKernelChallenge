"""Gate-0 CPU replays on the round-2 c1b stamps (box 0640: V1s, read-only flush, judge seeds, 150 replays x 2 procs).
All times us from the replay's earliest CTA start.  Models (per replay, per CTA c):
  M0  reproduce today's end from the stamps (sanity: end = max exit)
  M1  'boundary-free B': B starts at the CTA's own A end + d (job switch prefetched: x/inter in smem, readiness known),
      B processing per CTA as measured (firstB -> Bdone), later B-job entry spins removed and each later switch costs d
      instead of the measured x-load (sx): Bdone' = Adone + d + (Bdone - firstB) - extra_spin - (nBj - 1) * (sx - d)
  M2  M1 + dynamic B tail: every CTA's B work rebalanced so all CTAs end together (fluid), + half a unit of granularity
  M3  M1 + M2 + barrier replaced by nothing (lower bound of end-of-kernel work: max Bdone' + final only)
Barrier / final / arrive offsets are carried over per CTA from the measured stamps.
"""
import numpy as np
from tl import load, col, ranges, JOBS, RBA, RBB, G

np.set_printoptions(precision=2, suppress=True, linewidth=160)


def nj(units, rb):
    return len(set(u // rb for u in units))


def run(bs, p, d=0.15, sx=0.26):
    a = load(p, 'V1s', bs)
    J = JOBS[bs]; rg = ranges(J, bs)
    nB = np.array([len(x[1]) for x in rg], float)
    nBj = np.array([nj(x[1], RBB) for x in rg], float)
    Ad, fB, Bd, arr, pas, ex = (col(a, s) for s in (2, 12, 3, 16, 4, 5))
    s10, s11, ssum = col(a, 10), col(a, 11), col(a, 14)
    extra = np.clip(ssum - (s11 - s10), 0, None)               # spins at the later B-job entries
    ok = np.all(np.isfinite(np.stack([Ad, fB, Bd, arr, ex, s10, s11, ssum], 0)), axis=(0, 2))
    Ad, fB, Bd, arr, pas, ex, extra = (x[ok] for x in (Ad, fB, Bd, arr, pas, ex, extra))
    end0 = np.nanmax(ex, 1)
    bar_lat = np.nanmax(pas, 1) - np.nanmax(arr, 1)              # barrier latency after the last arrive
    fin = np.nanmax(ex, 1) - np.nanmax(pas, 1)                   # final, slowest CTA
    arr_off = arr - Bd                                           # Bdone -> arrive (WS_JOIN, FINPF loads, CTA_SYNC)
    bproc = Bd - fB                                              # first B landed -> B done
    # M1
    Bd1 = Ad + d + bproc - extra - (nBj - 1) * max(sx - d, 0)
    end1 = np.nanmax(Bd1 + arr_off, 1) + bar_lat + fin
    # M2: fluid rebalance of B work with per-CTA speed (units / us) from the measured B processing
    spd = nB / np.maximum(bproc - extra - (nBj - 1) * max(sx - d, 0), 1e-3)   # units per us (incl. its tail, conservative)
    st = Ad + d
    tot = nB.sum()
    # solve sum_c spd_c * (T - st_c)^+ = tot by bisection per replay
    T = np.empty(len(st))
    for r in range(len(st)):
        lo, hi = st[r].min(), st[r].max() + 2 * tot / spd[r].sum()
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (spd[r] * np.clip(mid - st[r], 0, None)).sum() < tot: lo = mid
            else: hi = mid
        T[r] = hi
    tu = np.median(1.0 / spd)
    end2 = T + 0.5 * tu + np.nanmedian(arr_off) + bar_lat + fin
    end3 = T + 0.5 * tu + fin
    med = lambda x: float(np.median(x))
    return dict(end0=med(end0), end1=med(end1), end2=med(end2), end3=med(end3), g1=med(end0 - end1), g2=med(end0 - end2),
                g3=med(end0 - end3), bar=med(bar_lat), fin=med(fin), arr=float(np.nanmedian(arr_off)), tu=tu,
                nrep=int(ok.sum()))


if __name__ == '__main__':
    for d in (0.1, 0.3, 0.5):
        print(f'--- d (prefetched switch cost) = {d} us; sx (measured x reload per switch) = 0.26')
        for bs in ('bs1', 'bs8', 'bs16'):
            for p in ('p1', 'p2'):
                r = run(bs, p, d=d)
                print(f'{bs:5s} {p}: end today {r["end0"]:.2f} | M1 boundary-free {r["end1"]:.2f} (gain {r["g1"]:.2f}) | '
                      f'M2 +dyn B tail {r["end2"]:.2f} (gain {r["g2"]:.2f}) | M3 no barrier {r["end3"]:.2f} (gain {r["g3"]:.2f}) '
                      f'| bar {r["bar"]:.2f} fin {r["fin"]:.2f} arr_off {r["arr"]:.2f} t_unit {r["tu"]:.2f} n={r["nrep"]}')
