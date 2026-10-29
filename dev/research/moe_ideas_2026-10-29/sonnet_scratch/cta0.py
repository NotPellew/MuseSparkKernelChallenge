# Is CTA 0 (or any CTA) systematically critical? Per-CTA medians over replays for V1s.
import numpy as np
R='h200/results/round2_opus1/'
names = ['start','routed','A_done','B_done','bar_pass','exit','firstA','lastA','spin_in','spin_out','firstB','lastB','bar_arrive','h_lastA','h_all','spin_sum','spin_cnt','mwA','mwB']
d=np.load(R+'stp_cta_h200_p1.npz')
for bs in (1,8,16):
    for arm in ('V1s','V2fs'):
        a=d[f'{arm}_bs{bs}']  # (rep,cta,19)
        ex=a[:,:,5]; arr=a[:,:,12]
        # exit relative to the replay's median exit
        rel=ex-np.nanmedian(ex,axis=1,keepdims=True)
        arel=arr-np.nanmedian(arr,axis=1,keepdims=True)
        m=np.nanmedian(rel,axis=0); am=np.nanmedian(arel,axis=0)
        top=np.argsort(-m)[:6]
        crit=np.nanargmax(np.where(np.isnan(ex),-1,ex),axis=1)
        critA=np.nanargmax(np.where(np.isnan(arr),-1,arr),axis=1)
        print(f'{arm} bs{bs}: top CTAs by median exit-rel-to-median:',[(int(i),round(float(m[i]),2)) for i in top],
              '| CTA0 arrive-rel %.2f exit-rel %.2f | crit(exit)==0: %d/150 | crit(arrive)==0: %d/150'%(am[0],m[0],(crit==0).sum(),(critA==0).sum()))
        # exit_max vs exit_max excluding cta0
        e1=np.nanmax(ex,axis=1); e2=np.nanmax(np.delete(ex,0,axis=1),axis=1)
        print(f'   exit_max med {np.median(e1):.2f}  excluding CTA0: {np.median(e2):.2f}  (CTA0 costs {np.median(e1-e2):.2f} us)')
        # CTA0 phases vs median CTA
        for k in (0,1,6,2,10,3,12,4,5):
            print(f'      {names[k]}: cta0 {np.nanmedian(a[:,0,k]):.2f} vs med-CTA {np.nanmedian(np.nanmedian(a[:,:,k],axis=1)):.2f}',end=';')
        print()
