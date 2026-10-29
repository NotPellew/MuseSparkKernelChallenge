# Kernel-split replay: A kernel | B kernel (+PDL edge 0.512 us MEASURED riders R2) vs fused (per-job doneA credit, Lc 1.0).
# In the split, B-kernel CTAs pre-issue their first 3 B units before griddepcontrol.wait, so only the readiness time changes:
#   split ready = max over ALL CTAs of A_done + 0.512 ; fused ready = max over the job's owners + Lc
import sys; sys.path.insert(0,'dev/research/moe_ideas_2026-10-29/sonnet_scratch')
import numpy as np
R='h200/results/round2_opus1/'; G=132; md=lambda a,c:(a*c)//G; J={1:3,8:5,16:15}
for bs in (1,8,16):
    j=J[bs]; d=np.load(R+'stp_cta_h200_p1.npz'); a=d[f'V1s_bs{bs}']
    if bs==1:
        continue
    nA=np.array([md(j*512,c+1)-md(j*512,c) for c in range(G)]); nB=np.array([md(j*256,c+1)-md(j*256,c) for c in range(G)])
    jobA=np.array([((md(j*512,c)+md(j*512,c+1))//2)>>9 for c in range(G)])
    out=[]
    for r in range(a.shape[0]):
        x=a[r]
        if np.isnan(x[:,[2,3,6,10,12]]).any(): continue
        tauB=(x[:,3]-x[:,10])/nB; Ad=x[:,2]
        lastA=np.array([Ad[jobA==jj].max() for jj in range(j)])
        for name,ready in (('fused',lastA+1.0),('split',np.full(j,Ad.max()+0.512))):
            bd=np.maximum(Ad,ready[jobA])+tauB*nB
            out.append((name,bd.max()))
    f=np.median([v for n,v in out if n=='fused']); s=np.median([v for n,v in out if n=='split'])
    print(f'bs{bs}: B_done_max fused-model {f:.2f} | split-model {s:.2f} (split costs {s-f:+.2f} us before the 2nd edge) ; + 3rd kernel edge 0.512 + final kernel vs barrier 0.42')
