"""Per-CTA timeline ledger from the round-2 c1b stamps (box 0640, read-only flush, judge seeds, 150 replays x 2 procs).
CPU only. Slots (make_stp.py): 0 start 1 routed 2 A done 3 B done 4 barrier passed 5 exit | 8 first A landed 9 last A
landed 10/11 first B spin entry/exit 12 first B landed 13 last B landed 16 barrier arrive 17 helper A credit 18 helper
all epis | dur: 14 spin sum (us) 15 spin count 19/20 warp-0 weight wait A/B (us).  Times in us from replay's earliest start.
"""
import numpy as np

R = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/round2_opus1/'
SL = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18, 14, 15, 19, 20]
I = {s: i for i, s in enumerate(SL)}
G, RBA, RBB = 132, 512, 256
JOBS = {'bs1': 3, 'bs8': 5, 'bs16': 15}


def mdiv(a, c):
    return a * c // G


def ranges(J, bs):
    """per CTA: A unit list, B unit list (global unit ids job*RB + rb) in processing order (c1b WS builds)."""
    out = []
    for c in range(G):
        if bs == 'bs1':  # TINY: unitready TG, G0 = ceil(J/2) jobs
            J0 = (J + 1) // 2
            nA0, nA1, nB0, nB1 = J0 * RBA, (J - J0) * RBA, J0 * RBB, (J - J0) * RBB
            A = list(range(mdiv(nA0, c), mdiv(nA0, c + 1))) + list(range(nA0 + mdiv(nA1, c), nA0 + mdiv(nA1, c + 1)))
            B = list(range(mdiv(nB0, c), mdiv(nB0, c + 1))) + list(range(nB0 + mdiv(nB1, c), nB0 + mdiv(nB1, c + 1)))
        else:
            nA, nB = J * RBA, J * RBB
            A = list(range(mdiv(nA, c), mdiv(nA, c + 1)))
            B = list(range(mdiv(nB, c), mdiv(nB, c + 1)))
        out.append((A, B))
    return out


def load(p, arm, bs):
    z = np.load(R + f'stp_cta_h200_{p}.npz')
    return z[f'{arm}_{bs}'].astype(np.float64)  # rounds x G x 19


def col(a, s):
    return a[:, :, I[s]]


if __name__ == '__main__':
    np.set_printoptions(precision=2, suppress=True, linewidth=160)
    for bs in ('bs1', 'bs8', 'bs16'):
        J = JOBS[bs]
        rg = ranges(J, bs)
        nA = np.array([len(x[0]) for x in rg]); nB = np.array([len(x[1]) for x in rg])
        for p in ('p1', 'p2'):
            a = load(p, 'V1s', bs)
            md = lambda s: np.nanmedian(col(a, s), axis=0)          # per-CTA median over replays
            # per replay: max over CTAs, then median over replays
            mxr = lambda s: float(np.nanmedian(np.nanmax(col(a, s), axis=1)))
            mdr = lambda s: float(np.nanmedian(np.nanmedian(col(a, s), axis=1)))
            fa, la, ad, f10, f11, fb, lb, bd, arr, pas, ex = (mdr(s) for s in (8, 9, 2, 10, 11, 12, 13, 3, 16, 4, 5))
            print(f'== {bs} {p}  J={J}  units/CTA A {nA.min()}-{nA.max()} B {nB.min()}-{nB.max()}')
            print(f'   median CTA: start->firstA {fa:.2f}  lastA {la:.2f}  Adone {ad:.2f}  spin {f10:.2f}->{f11:.2f}  firstB {fb:.2f}'
                  f'  lastB {lb:.2f}  Bdone {bd:.2f}  arrive {arr:.2f}  pass {pas:.2f}  exit {ex:.2f}')
            print(f'   max CTA   : firstA {mxr(8):.2f}  lastA {mxr(9):.2f}  Adone {mxr(2):.2f}  credit {mxr(17):.2f}  firstB {mxr(12):.2f}'
                  f'  lastB {mxr(13):.2f}  Bdone {mxr(3):.2f}  helperall {mxr(18):.2f}  arrive {mxr(16):.2f}  pass {mxr(4):.2f}  exit {mxr(5):.2f}')
            # per-unit cadence
            aspan = md(9) - md(8); bspan = md(13) - md(12)
            ka = np.polyfit(nA - 1, aspan, 1); kb = np.polyfit(nB - 1, bspan, 1)
            print(f'   A cadence {ka[0]:.3f} us/unit (+{ka[1]:.2f})   B cadence {kb[0]:.3f} us/unit (+{kb[1]:.2f})')
            # pieces (median over CTAs of per-CTA medians)
            q = lambda v: float(np.nanmedian(v))
            print(f'   A tail (Adone-lastA) {q(md(2)-md(9)):.2f}  credit lag (credit-Adone) {q(md(17)-md(2)):.2f}'
                  f'  own Adone->firstB {q(md(12)-md(2)):.2f}  spin sum {q(md(14))/1:.2f} (count {q(md(15)):.1f})'
                  f'  spin-exit->firstB landed {q(md(12)-md(11)):.2f}')
            print(f'   B tail (Bdone-lastB) {q(md(3)-md(13)):.2f}  Bdone->arrive {q(md(16)-md(3)):.2f}  helper-all - Bdone {q(md(18)-md(3)):.2f}'
                  f'  barrier (pass - max arrive) {mxr(4)-mxr(16):.2f}  final (exit-pass) {q(md(5)-md(4)):.2f}')
            print(f'   weight wait A {q(md(19)):.2f} B {q(md(20)):.2f}  (A span {q(aspan):.2f}, B span {q(bspan):.2f})')
