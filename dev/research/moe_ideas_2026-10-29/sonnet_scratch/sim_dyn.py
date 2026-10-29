# Gate 0 (CPU): static c1b schedule (observed) vs a unified dynamic ticket queue, replayed on the round-2 per-CTA stamps (V1s arm).
# per CTA per replay: tauA=(A_done-firstA)/nA, tauB=(B_done-firstB)/nB (consumer cadence incl. its own stalls), start=firstA landed.
# dynamic: tickets = all A units (job-major) then all B units (job-major); a CTA keeps `depth` claimed units (current + pending, = ring prefetch);
# B(e) can start at max(A(e) last finish)+Lc (credit lag + acquire poll). Claim cost hidden by the claim-ahead (claim RTT Lq shifts availability only at queue end).
import numpy as np, heapq, sys
R='h200/results/round2_opus1/'
UNITS={1:(12,6,3),8:(19,10,5),16:(58,29,15)}   # A/CTA, B/CTA (median), jobs J
NJA={1:1536,8:2508,16:7656}                     # total A units (A per CTA * 132 approx; refined below)
def sim_dynamic(tauA,tauB,start,NA,NB,J,depth,Lc,Lq,sw=0.0):
    C=len(tauA)
    # ticket k<NA: A unit of job k*J//NA ; else B unit of job ((k-NA)*J)//NB
    jobA=(np.arange(NA)*J)//NA; jobB=(np.arange(NB)*J)//NB
    remA=np.bincount(jobA,minlength=J).astype(int)      # A units left per job
    readyJ=np.full(J,np.inf); lastfinA=np.zeros(J)
    nxt=0
    free=[(start[c],c) for c in range(C)]  # time CTA can begin its next unit processing, with pending list
    # event sim: each CTA has queue of claimed tickets; claim happens when CTA starts a unit (keeps depth-1 pending)
    pend=[[] for _ in range(C)]; cur_end=np.array(start,float).copy()
    # initial claims: each CTA claims `depth` tickets at its start, in start order
    order=np.argsort(start)
    claim_time=lambda c,t: t
    heap=[]
    def claim(c,t):
        nonlocal nxt
        if nxt<NA+NB:
            k=nxt; nxt+=1; pend[c].append(k); return True
        return False
    for c in order:
        for _ in range(depth): claim(c,start[c])
    for c in range(C): heapq.heappush(heap,(start[c],c))
    done_t=np.zeros(C)
    # process in time order: when CTA c is free at t it starts its next pending unit
    lastjob=[-1]*C
    while heap:
        t,c=heapq.heappop(heap)
        if not pend[c]: done_t[c]=t; continue
        k=pend[c].pop(0)
        if k<NA:
            j=jobA[k]; dur=tauA[c]+(sw if lastjob[c]!=(0,j) else 0); lastjob[c]=(0,j)
            fin=t+dur; remA[j]-=1; lastfinA[j]=max(lastfinA[j],fin)
            if remA[j]==0: readyJ[j]=lastfinA[j]+Lc
        else:
            j=jobB[k-NA]
            # need readiness: it may not be known yet (A units of j still running); defer by re-queue if inf
            if not np.isfinite(readyJ[j]):
                # wait until all A done: push back after the earliest pending finish -> approximate by retry slightly later
                pend[c].insert(0,k); heapq.heappush(heap,(t+0.05,c)); continue
            st=max(t,readyJ[j]); dur=tauB[c]+(sw if lastjob[c]!=(1,j) else 0); lastjob[c]=(1,j)
            fin=st+dur
        # claim replacement when the unit starts (ring slot freed at consume): claim latency Lq only matters at queue end
        claim(c,t+Lq)
        heapq.heappush(heap,(fin,c))
    return done_t.max(), done_t
def run(proc,bs,depth,Lc=1.0,Lq=0.0,sw=0.0,verbose=False):
    d=np.load(R+f'stp_cta_h200_{proc}.npz'); a=d[f'V1s_bs{bs}']
    nA,nB,J=UNITS[bs]
    res=[]
    for r in range(a.shape[0]):
        x=a[r]; ok=~np.isnan(x[:,2])&~np.isnan(x[:,3])&~np.isnan(x[:,6])&~np.isnan(x[:,10])
        if ok.sum()<120: continue
        x=x[ok]
        tauA=(x[:,2]-x[:,6])/nA; tauB=(x[:,3]-x[:,10])/nB      # includes ~1 unit of tail but fine
        # fix: first unit landed -> add 1 unit tail to start: start = firstA
        start=x[:,6]
        NA=int(round(nA*ok.sum())); NB=int(round(nB*ok.sum()))
        obs=np.nanmax(x[:,12])                   # barrier_arrive max (observed static)
        # static model: own A -> own B with wait for global ready
        gready=np.max(x[:,2])+Lc
        sA=start+tauA*nA                        # = A_done
        sB=np.maximum(sA,gready*0+np.where(True,gready,0)) + 0   # ignore; use observed instead
        dyn,dt=sim_dynamic(tauA,tauB,start,NA,NB,J,depth,Lc,Lq,sw)
        # compare: observed last B_done max vs dyn
        res.append((np.max(x[:,3]),dyn,np.mean(x[:,3])))
    res=np.array(res)
    return np.median(res[:,0]),np.median(res[:,1]),np.median(res[:,2]), np.median(res[:,0]-res[:,1])
if __name__=='__main__':
    for proc in ('p1','p2'):
        for bs in (1,8,16):
            for depth in (1,2,3):
                for Lc in (1.0,):
                    o,dy,mn,g=run(proc,bs,depth,Lc=Lc)
                    print(f'{proc} bs{bs} depth{depth} Lc{Lc}: static B_done_max {o:.2f} mean {mn:.2f} | dynamic {dy:.2f} | median gain {g:.2f}')
