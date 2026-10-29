# Per-unit cadence by the job a CTA streams (A phase: contiguous range inside one job for most CTAs); V1s and V2fs (no math) arms.
import numpy as np, json
R='h200/results/round2_opus1/'
G=132; md=lambda a,c:(a*c)//G
TOK=json.load(open('dev/research/moe_ideas_2026-10-29/sonnet_scratch/routing.json'))
for bs in (8,16):
    toks=TOK[str(bs)]['tokens_per_expert']; j=len(toks)
    a0=np.array([md(j*512,c) for c in range(G+1)]); b0=np.array([md(j*256,c) for c in range(G+1)])
    for arm in ('V1s','V2fs','V1n_skip'):
        if arm=='V1n_skip': continue
        for p in ('p1',):
            d=np.load(R+f'stp_cta_h200_{p}.npz'); a=d[f'{arm}_bs{bs}']
            tauA=np.nanmedian((a[:,:,7]-a[:,:,6]),axis=0)/np.maximum(a0[1:]-a0[:-1]-1,1)   # first->last A landed, nA-1 intervals
            tauB=np.nanmedian((a[:,:,11]-a[:,:,10]),axis=0)/np.maximum(b0[1:]-b0[:-1]-1,1)
            # job of CTA = job at the middle of its range
            jA=((a0[:-1]+a0[1:])//2)>>9; jB=((b0[:-1]+b0[1:])//2)>>8
            rows=[]
            for jj in range(j):
                mA=jA==jj; mB=jB==jj
                rows.append(f'job{jj}(t={toks[jj]}): A {np.median(tauA[mA]):.3f}us/unit(n={mA.sum()}) B {np.median(tauB[mB]):.3f}(n={mB.sum()})')
            print(f'{arm} {p} bs{bs}:'); print('   '+'\n   '.join(rows))
