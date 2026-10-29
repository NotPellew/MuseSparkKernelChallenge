import sys; sys.path.insert(0,'/tmp/d1'); from replay import *
AB={'bs1':0.9672,'bs8':1.0176,'bs16':1.0216}
for bs in ('bs1','bs8','bs16'):
  F=fit(bs,1); base=('lag',2) if TGB[bs] else 'phase'
  best=None
  for L in np.arange(0,3.01,0.05):
    r=sim(F,base,L); e=abs(np.nanmedian(r['bstart'])-np.nanmedian(F['meas_s12']))
    if best is None or e<best[0]: best=(e,L,r)
  L=best[1]
  G0=dict(F); G0['cA']=F['cA'].copy(); G0['cB']=F['cB'].copy(); G0['cA'][2]=0; G0['cB'][2]=0  # free job switches
  for nm,FF in (('fitted job cost',F),('free switches',G0)):
    b=sim(FF,base,L)['bmax']; outs=[]
    for o in ('phase',('lag',2),('lag',3),('lag',4),('lag',5),('lag',8),('lag',15)):
      if o!='phase' and o[1]>JOBS[bs]: continue
      outs.append((o,sim(FF,o,L)['bmax']-b))
    for Lx in (0,L):
      pass
    print(bs,nm,' '.join(f"{str(o)}:{d:+.2f}" for o,d in outs))
  # pure readiness bubble: L=0 and free switches = lower bound of the wait part
  b=sim(G0,base,0)['bmax']; print(bs,'free sw + zero pub lag', ' '.join(f"{str(o)}:{sim(G0,o,0)['bmax']-b:+.2f}" for o in ('phase',('lag',2),('lag',3)) if o=='phase' or o[1]<=JOBS[bs]))
  a=load(1,bs); print(bs,'measured median per-CTA own-A->first-B',round(np.nanmedian(a[:,:,ix[12]]-a[:,:,ix[2]]),2),'B-end spread max-med',round(np.nanmedian(np.nanmax(a[:,:,ix[3]],1)-np.nanmedian(a[:,:,ix[3]],1)),2))
