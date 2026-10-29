"""Per-CTA ledger + job-switch regression from the round-2 c1b stamps (box 0640, read-only flush, judge seeds).
CPU only. Columns: stp_run.py CTA_SLOTS + CTA_DUR."""
import numpy as np, sys
R = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/round2_opus1/'
SL = [0,1,2,3,4,5,8,9,10,11,12,13,16,17,18,14,15,19,20]
I = {s: i for i, s in enumerate(SL)}
G = 132
RBA, RBB = 512, 256
JOBS = {'bs1': 3, 'bs8': 5, 'bs16': 15}

def ranges(J, bs):
    """per CTA: (A unit list, B unit list) in processing order, as global unit ids (job*RB + rb)"""
    out = []
    for c in range(G):
        if bs == 'bs1':  # TG: G0 = ceil(J/2) jobs
            J0 = (J + 1) // 2
            nA0, nA1, nB0, nB1 = J0*RBA, (J-J0)*RBA, J0*RBB, (J-J0)*RBB
            A = list(range(nA0*c//G, nA0*(c+1)//G)) + list(range(nA0 + nA1*c//G, nA0 + nA1*(c+1)//G))
            B = list(range(nB0*c//G, nB0*(c+1)//G)) + list(range(nB0 + nB1*c//G, nB0 + nB1*(c+1)//G))
        else:
            nA, nB = J*RBA, J*RBB
            A = list(range(nA*c//G, nA*(c+1)//G)); B = list(range(nB*c//G, nB*(c+1)//G))
        out.append((A, B))
    return out

def nsw(units, rb):
    js = [u // rb for u in units]
    return len(set(js)), js

for p in ('p1', 'p2'):
    z = np.load(R + f'stp_cta_h200_{p}.npz')
    for bs in ('bs1', 'bs8', 'bs16'):
        a = z[f'V1s_{bs}'].astype(np.float64)   # rounds x G x 19
        med = np.nanmedian(a, axis=0)            # per-CTA medians over replays
        J = JOBS[bs]; rg = ranges(J, bs)
        nA = np.array([len(x[0]) for x in rg]); nB = np.array([len(x[1]) for x in rg])
        jA = np.array([nsw(x[0], RBA)[0] for x in rg]); jB = np.array([nsw(x[1], RBB)[0] for x in rg])
        aspan = med[:, I[2]] - med[:, I[8]]       # consumer A done - first A landed
        bspan = med[:, I[3]] - med[:, I[12]]      # consumer B done - first B landed
        # regression a_span = k*nA + s*(jobs-1) + c0
        X = np.stack([nA, jA - 1, np.ones(G)], 1)
        ka, *_ = np.linalg.lstsq(X, aspan, rcond=None)
        Xb = np.stack([nB, jB - 1, np.ones(G)], 1)
        kb, *_ = np.linalg.lstsq(Xb, bspan, rcond=None)
        # per-job A completion (helper credit, slot 17) -> readiness of job j = max over A owners
        cred = a[:, :, I[17]]
        firstb = a[:, :, I[12]]; spin = a[:, :, I[15]]
        # B entry job of each CTA and its readiness
        jfirstB = np.array([x[1][0] // RBB if x[1] else -1 for x in rg])
        owners = {j: [c for c in range(G) if any(u // RBA == j for u in rg[c][0])] for j in range(J)}
        ready = np.stack([np.nanmax(cred[:, owners[j]], axis=1) for j in range(J)], 1)  # rounds x J
        own_end = a[:, :, I[2]]
        wait_model = np.array([ready[:, jfirstB[c]] - own_end[:, c] for c in range(G)]).T  # rounds x G
        print(f'{p} {bs}: J={J} nA {nA.min()}-{nA.max()} jobsA {jA.min()}-{jA.max()} nB {nB.min()}-{nB.max()} jobsB {jB.min()}-{jB.max()}')
        print(f'   A span fit: {ka[0]:.3f} us/unit, {ka[1]:+.3f} us/extra job, c0 {ka[2]:.2f}; resid sd {np.std(aspan - X@ka):.2f}')
        print(f'   B span fit: {kb[0]:.3f} us/unit, {kb[1]:+.3f} us/extra job, c0 {kb[2]:.2f}; resid sd {np.std(bspan - Xb@kb):.2f}')
        print(f'   own A end -> first-B-job ready (helper credit max over owners), median CTA {np.nanmedian(wait_model):.2f}  p90 {np.nanpercentile(wait_model,90):.2f}')
        print(f'   measured: spin_sum med {np.nanmedian(spin):.2f}; first_b - a_done med {np.nanmedian(firstb - own_end):.2f}; credit lag med {np.nanmedian(cred - own_end):.2f}')
        print(f'   owners per job: {[len(owners[j]) for j in range(J)]}')
