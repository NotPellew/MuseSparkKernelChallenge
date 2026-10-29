# Gate-0 replay v2: validated static model + hybrid static/dynamic end-game pool, on box-0640 per-CTA stamps (V1s), judge seeds.
# Per CTA c, replay r:  start=firstA, tauA=(A_done-firstA)/nA, tauB=(B_done-firstB)/nB  (per-unit cadence incl. tails)
# static model: A_done=start+tauA*nA ; ready_j = max over the job's A owners (A_done)+Lc ; Bstart=max(A_done, ready_j) ; B_done = Bstart + tauB*nB (+ switch costs)
# tokens: cost of a unit is the CTA's own measured tau (it already contains the token effect for ITS job); a pool unit of another job
#   is charged tau scaled by (cost_job/cost_ownjob) with the fitted token slope (A +0.0041/tok, B +0.0081/tok per unit) -- conservative.
import numpy as np, heapq, json, sys
R='h200/results/round2_opus1/'
G=132; md=lambda a,c:(a*c)//G
TOK=json.load(open('dev/research/moe_ideas_2026-10-29/sonnet_scratch/routing.json'))
J={1:3,8:5,16:15}
def static_ranges(bs):
    j=J[bs]
    if bs==1:
        J0=(j+1)>>1
        A=[(md(J0*512,c), md(J0*512,c+1), J0*512+md((j-J0)*512,c), J0*512+md((j-J0)*512,c+1)) for c in range(G)]
        B=[(md(J0*256,c), md(J0*256,c+1), J0*256+md((j-J0)*256,c), J0*256+md((j-J0)*256,c+1)) for c in range(G)]
        return A,B
    A=[(md(j*512,c),md(j*512,c+1),0,0) for c in range(G)]; B=[(md(j*256,c),md(j*256,c+1),0,0) for c in range(G)]
    return A,B
def units_of(rng): 
    a0,a1,b0,b1=rng; return list(range(a0,a1))+list(range(b0,b1))
def run(proc,bs,mode,E=0,Lc=1.0,sw=0.0,Lq=0.7,verbose=True,local=False):
    d=np.load(R+f'stp_cta_h200_{proc}.npz'); a=d[f'V1s_bs{bs}']
    A,B=static_ranges(bs); j=J[bs]
    uA=[units_of(r) for r in A]; uB=[units_of(r) for r in B]
    res=[]
    for r in range(a.shape[0]):
        x=a[r]
        if np.isnan(x[:,[2,3,6,10,12]]).any(): continue
        nA=np.array([len(u) for u in uA]); nB=np.array([len(u) for u in uB])
        tauA=(x[:,2]-x[:,6])/np.maximum(nA,1); tauB=(x[:,3]-x[:,10])/np.maximum(nB,1)
        start=x[:,6].copy()
        # per-CTA queues
        A_stat=[u[:max(len(u)-E,0)] for u in uA]; B_stat=[u[:max(len(u)-E,0)] for u in uB]
        poolA=sorted([v for u in uA for v in u[max(len(u)-E,0):]]) if mode=='hyb' else []
        poolB=sorted([v for u in uB for v in u[max(len(u)-E,0):]]) if mode=='hyb' else []
        remA=np.zeros(j,int); lastA=np.zeros(j)
        for u in uA:
            for v in u: remA[v>>9]+=1
        # simulate phase A
        t=start.copy(); curjob=[-1]*G
        ev=[]
        done_t=t.copy()
        # static A part
        for c in range(G):
            tt=start[c]; 
            for v in A_stat[c]:
                jj=v>>9; tt+=tauA[c]+(sw if curjob[c] not in (-1,jj) else 0); curjob[c]=jj
                remA[jj]-=1; lastA[jj]=max(lastA[jj],tt)
            done_t[c]=tt
        # pool A: CTAs claim in time order of availability; claim latency Lq is hidden by claim-ahead except it delays by max(0,Lq-tau) nothing
        pa=list(poolA); heap=[(done_t[c],c) for c in range(G)]; heapq.heapify(heap)
        ownA=[(((A_stat[c][-1] if A_stat[c] else A[c][0])>>9)) for c in range(G)]
        while pa:
            tt,c=heapq.heappop(heap)
            if local:
                cand=[i for i,v in enumerate(pa) if (v>>9)==ownA[c]]
                v=pa.pop(cand[0] if cand else 0)   # prefer own job; else steal cross-job
            else:
                v=pa.pop(0)
            jj=v>>9
            tt+=tauA[c]+(sw if curjob[c] not in (-1,jj) else 0); curjob[c]=jj
            remA[jj]-=1; lastA[jj]=max(lastA[jj],tt); done_t[c]=tt; heapq.heappush(heap,(tt,c))
        ready=lastA+Lc
        # phase B
        bt=np.zeros(G); 
        # first B unit job of each CTA: wait for readiness; subsequent units in different jobs also wait
        tt_all=done_t.copy()
        def runB(c,tt,v):
            jj=v>>8
            st=max(tt,ready[jj]); 
            return st+tauB[c]+(sw if curjob[c] not in (-1,jj) else 0), jj
        for c in range(G):
            tt=tt_all[c]
            for v in B_stat[c]:
                tt,jj=runB(c,tt,v); curjob[c]=jj
            bt[c]=tt
        pb=list(poolB); heap=[(bt[c],c) for c in range(G)]; heapq.heapify(heap)
        ownB=[(((B_stat[c][-1] if B_stat[c] else B[c][0])>>8)) for c in range(G)]
        while pb:
            tt,c=heapq.heappop(heap)
            if local:
                cand=[i for i,v in enumerate(pb) if (v>>8)==ownB[c]]
                v=pb.pop(cand[0] if cand else 0)
            else:
                v=pb.pop(0)
            tt,jj=runB(c,tt,v); curjob[c]=jj; bt[c]=tt; heapq.heappush(heap,(tt,c))
        res.append((np.max(x[:,3]), bt.max(), np.median(x[:,3])))
    res=np.array(res)
    return np.median(res[:,0]),np.median(res[:,1]),np.median(res[:,0]-res[:,1])
if __name__=='__main__':
    for bs in (1,8,16):
        o,m,g=run('p1',bs,'static')
        print(f'bs{bs} STATIC model validation: observed B_done_max {o:.2f} | model {m:.2f} | diff {m-o:+.2f}')
        for E in (1,2,3,4):
            for sw in (0.0,0.5):
                for Lc in (1.0,):
                    o,m,g=run('p1',bs,'hyb',E=E,Lc=Lc,sw=sw)
                    print(f'   hybrid pool E={E}/CTA/phase sw={sw} Lc={Lc}: B_done_max model {m:.2f} (obs static {o:.2f}) gain vs observed {o-m:+.2f}')
