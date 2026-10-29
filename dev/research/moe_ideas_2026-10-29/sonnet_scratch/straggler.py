# Straggler ledger: last-arriving CTA vs the median CTA, per segment (V1s = c1b + write-only stamps, read-only flush, judge seeds).
import numpy as np
R='h200/results/round2_opus1/'
# cols: 0 start 1 routed 2 A_done 3 B_done 4 bar_pass 5 exit 6 firstA 7 lastA 8 spin_in 9 spin_out 10 firstB 11 lastB 12 arrive 15 spin_sum
def seg(a):
    s=a[:,0]; fa=a[:,6]; la=a[:,7]; ad=a[:,2]; fb=a[:,10]; lb=a[:,11]; bd=a[:,3]; ar=a[:,12]
    return dict(start=s, prologue=fa-s, Astream=la-fa, Atail=ad-la, wait=fb-ad, Bstream=lb-fb, Btail=bd-lb, arr_gap=ar-bd, arrive=ar)
for proc in ('p1',):
    d=np.load(R+f'stp_cta_h200_{proc}.npz')
    for bs in (1,8,16):
        for arm in ('V1s','V2fs'):
            A=d[f'{arm}_bs{bs}']
            rows=[]
            for r in range(A.shape[0]):
                a=A[r]; ok=~np.isnan(a[:,12])&~np.isnan(a[:,6])&~np.isnan(a[:,10])
                if ok.sum()<100: continue
                a=a[ok]; sg=seg(a)
                L=np.argmax(sg['arrive'])
                rows.append({k:(v[L]-np.median(v), np.median(v)) for k,v in sg.items()})
            keys=['start','prologue','Astream','Atail','wait','Bstream','Btail','arr_gap','arrive']
            m=lambda k,i: np.median([x[k][i] for x in rows])
            print(f'{proc} {arm} bs{bs} (n={len(rows)}): last-arriver minus median CTA, medians over replays (us):')
            print('   '+'  '.join(f'{k}={m(k,0):+.2f}' for k in keys), '| median-CTA absolute: '+' '.join(f'{k}={m(k,1):.2f}' for k in ['prologue','Astream','Atail','wait','Bstream','Btail']))
