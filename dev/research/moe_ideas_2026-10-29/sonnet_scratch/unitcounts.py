# Reconstruct per-CTA unit counts of c1b (muldiv partition, A and B split independently) and test whether the
# late-arriving CTAs are the ones with the most units.  G=132.
import numpy as np
R='h200/results/round2_opus1/'
G=132
def md(a,c): return (a*c)//G
J={1:3,8:5,16:15}
d=np.load(R+'stp_cta_h200_p1.npz')
for bs in (1,8,16):
    j=J[bs]
    nA=j*512; nB=j*256
    A=np.array([md(nA,c+1)-md(nA,c) for c in range(G)]); B=np.array([md(nB,c+1)-md(nB,c) for c in range(G)])
    if bs==1:  # TG: 2 groups J0=2 (jobs 0-1) and J1=1 (job 2); each group split independently
        J0=(j+1)>>1; a0=J0*512; a1=(j-J0)*512; b0=J0*256; b1=(j-J0)*256
        A=np.array([md(a0,c+1)-md(a0,c)+md(a1,c+1)-md(a1,c) for c in range(G)])
        B=np.array([md(b0,c+1)-md(b0,c)+md(b1,c+1)-md(b1,c) for c in range(G)])
    T=A+B
    print(f'bs{bs} J={j}: A in [{A.min()},{A.max()}], B in [{B.min()},{B.max()}], total min/med/max {T.min()}/{int(np.median(T))}/{T.max()}; ceil(T/G)={-(-T.sum()//G)}; #CTAs at max {int((T==T.max()).sum())}')
    # balanced alternative
    tot=nA+nB if bs!=1 else T.sum()
    Tb=np.array([md(tot,c+1)-md(tot,c) for c in range(G)])
    print('   balanced total: max',Tb.max(),'#at max',int((Tb==Tb.max()).sum()))
    for arm in ('V1s','V2fs'):
        a=d[f'{arm}_bs{bs}']
        arr=a[:,:,12]; ex=a[:,:,5]; bd=a[:,:,3]
        # regress per-replay arrival time minus replay median on unit count
        rel=arr-np.nanmedian(arr,axis=1,keepdims=True)
        m_by_T={int(t):float(np.nanmedian(rel[:,T==t])) for t in np.unique(T)}
        # fraction of replays whose latest arriver has the max unit count
        late=np.nanargmax(np.where(np.isnan(arr),-1,arr),axis=1)
        frac=np.mean(T[late]==T.max())
        # latest arriver stats
        print(f'   {arm}: median arrive-rel by total units {m_by_T}; latest arriver has max units in {frac*100:.0f}% of replays (random baseline {100*np.mean(T==T.max()):.0f}%)')
        # per-unit slope
        x=np.repeat(T[None,:],rel.shape[0],axis=0).astype(float)
        ok=~np.isnan(rel)
        sl=np.polyfit(x[ok],rel[ok],1)
        print(f'     arrive-rel slope vs unit count {sl[0]:.3f} us/unit (stream-time per unit ~1.1)')
