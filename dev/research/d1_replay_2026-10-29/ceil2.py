import sys; sys.path.insert(0,'/tmp/d1'); import replay as R; from replay import *
# transition drain after the first A->B: scale factor tf (1 = measured own each time, 0 = perfectly hidden)
src=open('/tmp/d1/replay.py').read()
for bs in ('bs1','bs8','bs16'):
  F=fit(bs,1); base=('lag',2) if TGB[bs] else 'phase'
  L=min(np.arange(0,3.01,0.05),key=lambda L: abs(np.nanmedian(sim(F,base,L)['bstart'])-np.nanmedian(F['meas_s12'])))
  G0=dict(F); G0['cA']=F['cA'].copy(); G0['cB']=F['cB'].copy(); G0['cA'][2]=0; G0['cB'][2]=0
  for tf in (1.0,0.5,0.0):
    def simtf(FF,o):
      own=FF['own']; x=dict(FF)
      # emulate: first transition full own, later ones tf*own -> approximate by charging own*(1+tf*(n-1))/n per transition
      n=1 if o=='phase' else o[1]-0  # A->B transitions per CTA = NG (lag) or 1 (phase)
      x['own']=own*(1+tf*(n-1))/n
      return sim(x,o,L)['bmax']
    b=simtf(G0,base)
    print(bs,f'free sw, later drains x{tf}:',' '.join(f"{str(o)}:{simtf(G0,o)-b:+.2f}" for o in ('phase',('lag',2),('lag',3),('lag',5),('lag',15)) if o=='phase' or o[1]<=JOBS[bs]))
