# Is per-CTA lateness persistent (CTA identity) across replays and across processes?  -> calibratable static partition.
import numpy as np
R='h200/results/round2_opus1/'
G=132; md=lambda a,c:(a*c)//G
J={1:3,8:5,16:15}
def counts(bs):
    j=J[bs]; nA=j*512; nB=j*256
    if bs==1:
        J0=(j+1)>>1; a0=J0*512; a1=(j-J0)*512; b0=J0*256; b1=(j-J0)*256
        A=np.array([md(a0,c+1)-md(a0,c)+md(a1,c+1)-md(a1,c) for c in range(G)])
        B=np.array([md(b0,c+1)-md(b0,c)+md(b1,c+1)-md(b1,c) for c in range(G)])
    else:
        A=np.array([md(nA,c+1)-md(nA,c) for c in range(G)]); B=np.array([md(nB,c+1)-md(nB,c) for c in range(G)])
    return A+B
D={p:np.load(R+f'stp_cta_h200_{p}.npz') for p in ('p1','p2','pwarm')}
for bs in (1,8,16):
    T=counts(bs)
    out={}
    for p,d in D.items():
        a=d[f'V1s_bs{bs}']
        arr=a[:,:,12]  # arrive
        rel=arr-np.nanmedian(arr,axis=1,keepdims=True)
        # remove unit-count effect (global slope)
        x=np.repeat(T[None,:],rel.shape[0],0).astype(float); ok=~np.isnan(rel)
        sl=np.polyfit(x[ok],rel[ok],1)[0]
        res=rel-sl*(x-np.median(T))
        out[p]=res
    def m(r): return np.nanmedian(r,axis=0)
    def split(r):
        h=r.shape[0]//2; return m(r[:h]),m(r[h:])
    from numpy import corrcoef
    c12=corrcoef(m(out['p1']),m(out['p2']))[0,1]
    a,b=split(out['p1']); csp=corrcoef(a,b)[0,1]
    # variance share: between-CTA (median per CTA) vs total, per process
    tot=np.nanvar(out['p1']); btw=np.nanvar(m(out['p1']))
    # how much would removing the per-CTA persistent offset (estimated on p2) reduce arrive_max of p1?
    off=m(out['p2'])
    arr1=D['p1'][f'V1s_bs{bs}'][:,:,12]
    base=np.nanmax(arr1,axis=1)
    adj=np.nanmax(arr1-off[None,:],axis=1)
    # (cross-process calibration: offsets learned on p2 applied to p1; units moved ~ off/1.2 per CTA => arrival shift -off)
    # also what about a damped (0.5) correction
    adj5=np.nanmax(arr1-0.5*off[None,:],axis=1)
    print(f'bs{bs}: slope vs units {np.polyfit(np.repeat(T[None,:],150,0)[~np.isnan(arr1)].astype(float),(arr1-np.nanmedian(arr1,axis=1,keepdims=True))[~np.isnan(arr1)],1)[0]:.2f} | corr per-CTA offsets p1 vs p2 {c12:.2f}, split-half within p1 {csp:.2f} | between-CTA var share {btw/tot:.2f} (sd of offsets {np.sqrt(btw):.2f} us) | arrive_max {np.median(base):.2f} -> calibrated(full) {np.median(adj):.2f}, half {np.median(adj5):.2f}  (gain {np.median(base-adj):.2f} / {np.median(base-adj5):.2f})')
