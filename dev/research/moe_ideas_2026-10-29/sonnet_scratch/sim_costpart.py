# Idea 1 replay: token-cost-weighted static partition (A and B ranges cut by cumulative modeled cost instead of unit count), same model as sim2 static.
import numpy as np, json, sys
sys.path.insert(0,'dev/research/moe_ideas_2026-10-29/sonnet_scratch')
R='h200/results/round2_opus1/'
G=132; md=lambda a,c:(a*c)//G
TOK=json.load(open('dev/research/moe_ideas_2026-10-29/sonnet_scratch/routing.json'))
J={1:3,8:5,16:15}
def cut(cost):
    cs=np.concatenate([[0.],np.cumsum(cost)]); tot=cs[-1]
    b=[int(np.searchsorted(cs,tot*c/G,side='left')) for c in range(G+1)]; b[0]=0; b[-1]=len(cost)
    # choose the nearer boundary
    for c in range(1,G):
        t=tot*c/G; k=b[c]
        if k>0 and abs(cs[k-1]-t)<abs(cs[k]-t): b[c]=k-1
    return b
def model(proc,bs,wA,wB,Lc=1.0,sw=0.5):
    toks=np.array(TOK[str(bs)]['tokens_per_expert'],float); j=len(toks)
    d=np.load(R+f'stp_cta_h200_{proc}.npz'); a=d[f'V1s_bs{bs}']
    costA=np.repeat(1+wA*(toks-1),512); costB=np.repeat(1+wB*(toks-1),256)
    if bs==1: # keep TG segments: not touched by this idea; use static counts
        return None
    # static (muldiv) vs weighted ranges
    sA=[(md(j*512,c),md(j*512,c+1)) for c in range(G)]; sB=[(md(j*256,c),md(j*256,c+1)) for c in range(G)]
    bA=cut(costA); bB=cut(costB); wAr=[(bA[c],bA[c+1]) for c in range(G)]; wBr=[(bB[c],bB[c+1]) for c in range(G)]
    out={}
    for name,(rA,rB) in {'static':(sA,sB),'weighted':(wAr,wBr)}.items():
        res=[]
        for r in range(a.shape[0]):
            x=a[r]
            if np.isnan(x[:,[2,3,6,10,12]]).any(): continue
            nA0=np.array([e-s for s,e in sA]); nB0=np.array([e-s for s,e in sB])
            # cadence of CTA c for its OWN static job: tau_c ; cost scale for units of another job via weights
            jobA0=np.array([((s+e)//2)>>9 for s,e in sA]); jobB0=np.array([((s+e)//2)>>8 for s,e in sB])
            cA0=1+wA*(toks[jobA0]-1); cB0=1+wB*(toks[jobB0]-1)
            baseA=((x[:,2]-x[:,6])/nA0)/cA0; baseB=((x[:,3]-x[:,10])/nB0)/cB0      # token-free cadence of CTA c
            start=x[:,6]
            A_done=np.zeros(G); lastA=np.zeros(j); 
            for c in range(G):
                tt=start[c]; cj=-1
                for v in range(*rA[c]):
                    jj=v>>9; tt+=baseA[c]*(1+wA*(toks[jj]-1))+(sw if cj not in (-1,jj) else 0); cj=jj; lastA[jj]=max(lastA[jj],tt)
                A_done[c]=tt
            ready=lastA+Lc; Bd=np.zeros(G)
            for c in range(G):
                tt=A_done[c]; cj=-1
                for v in range(*rB[c]):
                    jj=v>>8; tt=max(tt,ready[jj])+baseB[c]*(1+wB*(toks[jj]-1))+(sw if cj not in (-1,jj) else 0); cj=jj
                Bd[c]=tt
            res.append((Bd.max(),np.max(x[:,3])))
        res=np.array(res); out[name]=(np.median(res[:,0]),np.median(res[:,1]))
    return out
# token weights from the per-job cadence table (bs8): A +0.0041/tok, B +0.0081/tok per unit, relative to 1.166
wA=0.0041/1.166; wB=0.0081/1.166
for bs in (8,16):
    for sw in (0.3,0.5):
        o=model('p1',bs,wA,wB,sw=sw)
        print(f'bs{bs} sw={sw}: model static {o["static"][0]:.2f} -> token-cost-weighted partition {o["weighted"][0]:.2f}  (gain {o["static"][0]-o["weighted"][0]:+.2f} us; observed static B_done_max {o["static"][1]:.2f})')
    # sensitivity to larger token weight (if the 5-token job cadence were as large as the 8-token fit)
    for mult in (1.0,2.0):
        o=model('p1',bs,wA*mult,wB*mult,sw=0.5)
        print(f'   token weight x{mult}: gain {o["static"][0]-o["weighted"][0]:+.2f}')
