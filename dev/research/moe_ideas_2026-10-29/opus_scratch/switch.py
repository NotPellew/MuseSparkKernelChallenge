"""Job-switch cost from the round-2 c1b per-CTA stamps (box 0640, read-only flush, judge seeds). CPU only.
Compares CTAs with the same unit count but 1 vs 2 jobs inside a phase (A: own A span; B: own B span incl. spins)."""
import numpy as np
R = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/round2_opus1/'
SL = [0,1,2,3,4,5,8,9,10,11,12,13,16,17,18,14,15,19,20]
I = {s: i for i, s in enumerate(SL)}
G, RBA, RBB = 132, 512, 256
JOBS = {'bs1': 3, 'bs8': 5, 'bs16': 15}

def ranges(J, bs):
    out = []
    for c in range(G):
        if bs == 'bs1':
            J0 = (J + 1) // 2
            nA0, nA1, nB0, nB1 = J0*RBA, (J-J0)*RBA, J0*RBB, (J-J0)*RBB
            A = list(range(nA0*c//G, nA0*(c+1)//G)) + list(range(nA0 + nA1*c//G, nA0 + nA1*(c+1)//G))
            B = list(range(nB0*c//G, nB0*(c+1)//G)) + list(range(nB0 + nB1*c//G, nB0 + nB1*(c+1)//G))
        else:
            nA, nB = J*RBA, J*RBB
            A = list(range(nA*c//G, nA*(c+1)//G)); B = list(range(nB*c//G, nB*(c+1)//G))
        out.append((A, B))
    return out

def njobs(units, rb):
    return len(set(u // rb for u in units))

for arm in ('V1s', 'V2fs'):
  for p in ('p1', 'p2'):
    z = np.load(R + f'stp_cta_h200_{p}.npz')
    for bs in ('bs1', 'bs8', 'bs16'):
        a = z[f'{arm}_{bs}'].astype(np.float64)
        med = np.nanmedian(a, axis=0)
        rg = ranges(JOBS[bs], bs)
        nA = np.array([len(x[0]) for x in rg]); nB = np.array([len(x[1]) for x in rg])
        jA = np.array([njobs(x[0], RBA) for x in rg]); jB = np.array([njobs(x[1], RBB) for x in rg])
        aspan = med[:, I[9]] - med[:, I[8]]   # first A landed -> last A landed (consumer warp 0), nA-1 intervals
        bspan = med[:, I[13]] - med[:, I[12]] # first B landed -> last B landed, nB-1 intervals
        spins = med[:, I[14]]; nsp = med[:, I[15]]
        line = f'{arm} {p} {bs}:'
        for name, span, n, j in (('A', aspan, nA, jA), ('B', bspan, nB, jB)):
            for nn in sorted(set(n)):
                s1 = span[(n == nn) & (j == 1)]; s2 = span[(n == nn) & (j == 2)]
                if len(s1) >= 3 and len(s2) >= 3:
                    line += f'  {name} n={nn}: 1job {np.median(s1):.2f} ({len(s1)}) 2job {np.median(s2):.2f} ({len(s2)}) d={np.median(s2)-np.median(s1):+.2f}'
        if arm == 'V1s':
            bs_ = bspan - (spins - med[:, I[11]] + med[:, I[10]])  # B span minus the spins after the first
            line += f' | B spin sum med 1job {np.median(spins[jB==1]):.2f} 2job {np.median(spins[jB==2]) if (jB==2).any() else float("nan"):.2f}'
        print(line)
