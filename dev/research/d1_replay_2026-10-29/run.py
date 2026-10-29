import sys; sys.path.insert(0,'/tmp/d1'); from replay import *
AB={'bs1':0.9672,'bs8':1.0176,'bs16':1.0216}  # box 0519: TG / hard5 (KB M-UNITREADY-TG)
res={}
for bs in ('bs1','bs8','bs16'):
  F=fit(bs,1); F2=fit(bs,2); base=('lag',2) if TGB[bs] else 'phase'
  best=None
  for L in np.arange(0,3.01,0.05):
    r=sim(F,base,L); e=abs(np.nanmedian(r['bstart'])-np.nanmedian(F['meas_s12']))
    if best is None or e<best[0]: best=(e,L,r)
  e,L,r=best; r2=sim(F2,base,L)
  print(f"{bs} fit A {F['cA'].round(3)} B {F['cB'].round(3)} L {L:.2f} | base p1 err {r['bmax']-F['meas_bmax']:+.2f} p2-holdout err {r2['bmax']-F2['meas_bmax']:+.2f} us (meas {F2['meas_bmax']:.2f}); median first-B err p2 {np.nanmedian(r2['bstart'])-np.nanmedian(F2['meas_s12']):+.2f}")
  row={}
  for swx in (0,0.2,0.4,0.6,0.8,1.0,1.5):
    out=[]
    for o in ('phase',('lag',2),('lag',3),('lag',4),('lag',5),('lag',8),('lag',15)):
      if o!='phase' and o[1]>JOBS[bs]: continue
      x=sim(F,o,L,swx); b=sim(F,base,L,swx); out.append((o,x['bmax']-b['bmax']))
    tg=[d for o,d in out if o==('lag',2)][0]-[d for o,d in out if o=='phase'][0]
    row[swx]=out
    print(f"   swx {swx:.1f}: TG-phase {tg:+.2f} (A/B 0519 implies {(AB[bs]-1)*F['meas_end']:+.2f}) | "+' '.join(f"{str(o)}:{d:+.2f}" for o,d in out))
