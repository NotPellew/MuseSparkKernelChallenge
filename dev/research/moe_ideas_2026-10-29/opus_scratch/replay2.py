"""Gate-0 CPU replays v2 on the round-2 c1b stamps (box 0640, V1s, read-only flush, judge seeds, 150 replays x 2 procs).
Per replay r, CTA c (us from the replay's earliest CTA start). All B-side effects carried over from the CTA's own measured
B processing; barrier latency / final / Bdone->arrive carried over per replay / CTA.
  M0   today's in-kernel end (max exit)
  M1   staged switches + TG ordering: B starts at the CTA's own A end + d; later B-entry spins removed; every B job switch
       and (bs8 / bs16: TG's extra A and B segment switches) cost d each
  M1b  M1 + total-balanced static split: per-CTA A+B unit totals floor/ceil of the mean (ceil to the CTAs with the
       fewest A units); B processing rescaled by the CTA's own B cadence
  M2   M1 + dynamic B (fluid: every CTA busy until a common end T*, + half a unit of granularity), A static
d = staged switch cost (us); sx = measured x-reload + landing per switch today (spin exit -> first B landed, 0.26 us).
"""
import numpy as np
from tl import load, col, ranges, JOBS, RBA, RBB, G

TG_EXTRA = {'bs1': 0, 'bs8': 2, 'bs16': 2}   # extra job switches per CTA when TG is added (A segment + B segment)


def nj(units, rb):
    return len(set(u // rb for u in units))


def models(bs, p, d=0.15, sx=0.26):
    a = load(p, 'V1s', bs)
    J = JOBS[bs]; rg = ranges(J, bs)
    nA = np.array([len(x[0]) for x in rg], float); nB = np.array([len(x[1]) for x in rg], float)
    nBj = np.array([nj(x[1], RBB) for x in rg], float)
    Ad, fB, lB, Bd, arr, pas, ex = (col(a, s) for s in (2, 12, 13, 3, 16, 4, 5))
    s10, s11, ssum = col(a, 10), col(a, 11), col(a, 14)
    ok = np.all(np.isfinite(np.stack([Ad, fB, lB, Bd, arr, ex, s10, s11, ssum], 0)), axis=(0, 2))
    Ad, fB, lB, Bd, arr, pas, ex, s10, s11, ssum = (x[ok] for x in (Ad, fB, lB, Bd, arr, pas, ex, s10, s11, ssum))
    extra = np.clip(ssum - (s11 - s10), 0, None)
    end0 = np.nanmax(ex, 1)
    bar = np.nanmax(pas, 1) - np.nanmax(arr, 1)
    fin = np.nanmax(ex, 1) - np.nanmax(pas, 1)
    aoff = arr - Bd
    cad = (lB - fB) / np.maximum(nB - 1, 1)                      # this CTA's B cadence (us / unit)
    bproc = Bd - fB - extra - (nBj - 1) * max(sx - d, 0) + TG_EXTRA[bs] / 2 * d   # B processing with staged switches
    Ad1 = Ad + TG_EXTRA[bs] / 2 * d                                # TG's extra A segment switch
    Bd1 = Ad1 + d + bproc
    end1 = np.nanmax(Bd1 + aoff, 1) + bar + fin
    # M1b: total-balanced split
    tot = int(nA.sum() + nB.sum()); base, rem = divmod(tot, G)
    order = np.argsort(nA, kind='stable')                         # fewest A units first get the +1
    T = np.full(G, base, float); T[order[:rem]] += 1
    nB2 = T - nA
    Bd1b = Ad1 + d + bproc + (nB2 - nB) * cad
    end1b = np.nanmax(Bd1b + aoff, 1) + bar + fin
    # M2: fluid dynamic B
    spd = nB / np.maximum(bproc, 1e-3)
    st = Ad1 + d
    Tst = np.empty(len(st))
    for r in range(len(st)):
        lo, hi = st[r].min(), st[r].max() + 2 * nB.sum() / spd[r].sum()
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (spd[r] * np.clip(mid - st[r], 0, None)).sum() < nB.sum(): lo = mid
            else: hi = mid
        Tst[r] = hi
    tu = float(np.median(1.0 / spd))
    end2 = Tst + 0.5 * tu + np.nanmedian(aoff) + bar + fin
    m = lambda x: float(np.median(x))
    return dict(end0=m(end0), g1=m(end0 - end1), g1b=m(end0 - end1b), g2=m(end0 - end2), bar=m(bar), fin=m(fin),
                aoff=float(np.nanmedian(aoff)), tu=tu, nB2=(nB2.min(), nB2.max()), n=int(ok.sum()))


if __name__ == '__main__':
    for d in (0.1, 0.2, 0.4):
        print(f'--- staged switch cost d = {d} us')
        for bs in ('bs1', 'bs8', 'bs16'):
            rr = [models(bs, p, d=d) for p in ('p1', 'p2')]
            f = lambda k: '/'.join(f'{r[k]:.2f}' for r in rr)
            print(f'{bs:5s} end today {f("end0")} | M1 boundary-free (TG + staged) {f("g1")} | M1b + total-balanced split {f("g1b")}'
                  f' | M2 + fluid dynamic B {f("g2")} | barrier {f("bar")} final {f("fin")} | t_unit {rr[0]["tu"]:.2f}'
                  f' | nB after balance {rr[0]["nB2"]}')
