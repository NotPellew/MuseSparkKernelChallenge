# CPU replay of the c1b skinny (WS) MoE schedule from per-CTA stamps (round2_opus1). Orders: phase (hard5), TG (2 groups), lag-NG.
import numpy as np, sys
R='/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/round2_opus1/'
S=[0,1,2,3,4,5,8,9,10,11,12,13,16,17,18,14,15,19,20]; ix={s:i for i,s in enumerate(S)}
G=132; RA,RB=512,256
JOBS={'bs1':3,'bs8':5,'bs16':15}; TGB={'bs1':True,'bs8':False,'bs16':False}
def split(n,c): return (n*c)//G
def segs(order,J):
  """per CTA list of (phase,job,count) in issue order. order: 'phase' | ('lag',NG). groups = contiguous job blocks."""
  if order=='phase': groups=[list(range(J))]
  else:
    NG=min(order[1],J); groups=[list(range((J*g)//NG,(J*(g+1))//NG)) for g in range(NG)]
  def share(ph,grp,c):
    R_=RA if ph=='A' else RB; n=len(grp)*R_; a,b=split(n,c),split(n,c+1); out=[]
    for j in range(len(grp)):
      lo,hi=max(a,j*R_),min(b,(j+1)*R_)
      if hi>lo: out.append((ph,grp[j],hi-lo))
    return out
  plan=[]
  for c in range(G):
    L=[]
    if order=='phase': L=share('A',groups[0],c)+share('B',groups[0],c)
    else:
      L+=share('A',groups[0],c)
      for g in range(1,len(groups)): L+=share('A',groups[g],c)+share('B',groups[g-1],c)
      L+=share('B',groups[-1],c)
    plan.append(L)
  return plan
def counts(plan,ph):
  n=np.array([sum(k for p,j,k in L if p==ph) for L in plan]); js=np.array([len([1 for p,j,k in L if p==ph]) for L in plan])
  sw=np.array([sum(1 for i in range(1,len(L)) if L[i][1]!=L[i-1][1] or L[i][0]!=L[i-1][0]) for L in plan])
  return n,js,sw
def load(p,bs):
  a=np.load(R+f'stp_cta_h200_p{p}.npz')['V1s_'+bs].astype(float); return a
def fit(bs,p):
  a=load(p,bs); m=lambda s: np.nanmean(a[:,:,ix[s]],0); J=JOBS[bs]
  plan=segs(('lag',2) if TGB[bs] else 'phase',J)
  nA,jA,_=counts(plan,'A'); nB,jB,_=counts(plan,'B')
  s8,s2,s12,s3,s5=m(8),m(2),m(12),m(3),m(5)
  XA=np.c_[np.ones(G),nA,jA]; cA=np.linalg.lstsq(XA,s2-s8,rcond=None)[0]; rA=(s2-s8)-XA@cA
  spin=m(14); sp1=np.nanmean(np.clip(a[:,:,ix[11]]-a[:,:,ix[10]],0,None),0); bw=np.clip(spin-sp1,0,None)
  XB=np.c_[np.ones(G),nB,jB]; yB=s3-s12-bw; cB=np.linalg.lstsq(XB,yB,rcond=None)[0]; rB=yB-XB@cB
  # readiness: ready(job) = max over A owners of their credit time for that job; credit at segment end ~ Adone of the segment
  own=np.percentile(s12-s2,5)
  post=np.nanmedian(np.nanmax(a[:,:,ix[5]],1)-np.nanmax(a[:,:,ix[3]],1))
  return dict(cA=cA,cB=cB,rA=rA,rB=rB,s8=s8,own=own,post=post,meas_end=np.nanmedian(np.nanmax(a[:,:,ix[5]],1)),
              meas_bmax=np.nanmedian(np.nanmax(a[:,:,ix[3]],1)),meas_s12=s12,meas_s2=s2,J=J)
def sim(F,order,L,swx=0.0,resid=1.0):
  """L = publication lag (credit -> visible to a waiter); swx = extra cost per phase/job switch (us) beyond fitted job term."""
  J=F['J']; plan=segs(order,J); uA0,uA,uAj=F['cA']; uB0,uB,uBj=F['cB']
  # pass 1: A segment end times per CTA (A units never wait); A of a job is credited when the CTA's run of that job ends
  t=F['s8'].copy(); credit=np.full((G,J),-np.inf); tA=np.zeros(G)
  # time-ordered event sim over CTAs, B may wait on ready(job). iterate: compute A credits assuming B waits from previous pass
  ready=np.full(J,0.0)
  for it in range(30):
    cred=np.full((G,J),-np.inf); fin=np.zeros(G); adone=np.zeros(G); bstart=np.full(G,np.nan)
    for c in range(G):
      t=F['s8'][c]+uA0+resid*F['rA'][c]; first=True; prev=None; pend=[]
      for ph,j,k in plan[c]:
        if ph=='A':
          t+= k*uA + uAj + (swx if prev is not None else 0); pend.append(j)
        else:
          if prev=='A' or prev is None:
            for jj in pend: cred[c,jj]=t
            pend=[]; t+=F['own']; adone[c]=t-F['own']
          t=max(t,ready[j]+L)
          if np.isnan(bstart[c]): bstart[c]=t; t+=uB0
          t+= k*uB + uBj + (swx if prev=='B' else 0)
        prev=ph
      fin[c]=t+resid*F['rB'][c]
    newready=np.array([cred[:,j][np.isfinite(cred[:,j])].max() for j in range(J)])
    if np.allclose(newready,ready): break
    ready=newready
  return dict(bmax=fin.max(),end=fin.max()+F['post'],fin=fin,bstart=bstart,adone=adone)
if __name__=='__main__':
  pass
